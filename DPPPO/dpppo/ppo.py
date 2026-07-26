"""PPO math and a compact DP-PPO trainer."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F

from dpppo.data import right_pad_token_ids
from dpppo.privacy import manual_dp_sgd_step, trainable_parameters, validate_ppo_epochs


def masked_mean(values: Tensor, mask: Tensor, eps: float = 1e-8) -> Tensor:
    mask = mask.to(dtype=values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(eps)


def masked_mean_per_row(values: Tensor, mask: Tensor, eps: float = 1e-8) -> Tensor:
    mask = mask.to(dtype=values.dtype)
    return (values * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(eps)


def logprobs_from_logits(logits: Tensor, labels: Tensor) -> Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)


def build_response_mask(sequence_length: int, query_length: int, response_length: int) -> Tensor:
    """Mask label positions corresponding to generated response tokens."""

    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2")
    mask = torch.zeros(sequence_length - 1, dtype=torch.long)
    if response_length <= 0:
        return mask
    start = max(query_length - 1, 0)
    end = min(start + response_length, sequence_length - 1)
    mask[start:end] = 1
    return mask


def compute_kl_rewards(
    scores: Tensor,
    logprobs: Tensor,
    ref_logprobs: Tensor,
    mask: Tensor,
    kl_coef: float,
) -> Tuple[Tensor, Tensor]:
    """Add scalar reward to the final generated token and KL penalty elsewhere."""

    mask = mask.to(dtype=logprobs.dtype)
    non_score_rewards = -kl_coef * (logprobs - ref_logprobs) * mask
    rewards = non_score_rewards.clone()
    for row, score in enumerate(scores):
        active = torch.nonzero(mask[row], as_tuple=False).flatten()
        if active.numel() > 0:
            rewards[row, active[-1]] += score
    return rewards, non_score_rewards


def compute_advantages(
    values: Tensor,
    rewards: Tensor,
    mask: Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> Tuple[Tensor, Tensor]:
    """Compute GAE advantages and returns over response tokens."""

    mask = mask.to(dtype=values.dtype)
    values = values * mask
    rewards = rewards * mask
    last_gae = torch.zeros(values.shape[0], dtype=values.dtype, device=values.device)
    reversed_advantages: List[Tensor] = []
    for t in reversed(range(rewards.shape[1])):
        next_values = values[:, t + 1] if t < rewards.shape[1] - 1 else 0.0
        delta = rewards[:, t] + gamma * next_values - values[:, t]
        last_gae = delta + gamma * lam * last_gae
        reversed_advantages.append(last_gae)
    advantages = torch.stack(list(reversed(reversed_advantages)), dim=1) * mask
    returns = advantages + values

    active = advantages[mask.bool()]
    if active.numel() > 1:
        advantages = (advantages - active.mean()) / active.std(unbiased=False).clamp_min(1e-8)
        advantages = advantages * mask
    return advantages.detach(), returns.detach()


def ppo_sample_losses(
    old_logprobs: Tensor,
    old_values: Tensor,
    rewards: Tensor,
    new_logprobs: Tensor,
    new_values: Tensor,
    mask: Tensor,
    cliprange: float = 0.2,
    cliprange_value: float = 0.2,
    vf_coef: float = 0.1,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Return one PPO loss per sequence for optional per-example DP clipping."""

    mask = mask.to(dtype=new_logprobs.dtype)
    advantages, returns = compute_advantages(old_values, rewards, mask, gamma=gamma, lam=lam)
    ratio = torch.exp(new_logprobs - old_logprobs)

    policy_losses = -advantages * ratio
    policy_losses_clipped = -advantages * torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)
    policy_loss_per_row = masked_mean_per_row(torch.maximum(policy_losses, policy_losses_clipped), mask)

    value_pred_clipped = torch.clamp(new_values, old_values - cliprange_value, old_values + cliprange_value)
    value_losses = (new_values - returns) ** 2
    value_losses_clipped = (value_pred_clipped - returns) ** 2
    value_loss_per_row = 0.5 * masked_mean_per_row(torch.maximum(value_losses, value_losses_clipped), mask) * vf_coef

    approx_kl = 0.5 * masked_mean((new_logprobs - old_logprobs) ** 2, mask)
    clipfrac = masked_mean((policy_losses_clipped > policy_losses).to(mask.dtype), mask)
    stats = {
        "policy/loss": policy_loss_per_row.mean().detach(),
        "policy/approx_kl": approx_kl.detach(),
        "policy/clipfrac": clipfrac.detach(),
        "value/loss": value_loss_per_row.mean().detach(),
        "returns/mean": masked_mean(returns, mask).detach(),
    }
    return policy_loss_per_row + value_loss_per_row, stats


@dataclass
class DPPPOConfig:
    batch_size: int = 256
    mini_batch_size: int = 16
    ppo_epochs: int = 1
    privacy_enabled: bool = True
    learning_rate: float = 1e-5
    kl_coef: float = 0.02
    gamma: float = 1.0
    lam: float = 0.95
    cliprange: float = 0.2
    cliprange_value: float = 0.2
    vf_coef: float = 0.1
    max_grad_norm: float = 1.0
    noise_multiplier: float = 1.0
    max_new_tokens: int = 64
    temperature: float = 0.7
    top_p: float = 0.95
    seed: int = 42
    device: str | None = None

    def __post_init__(self) -> None:
        validate_ppo_epochs(self.privacy_enabled, self.ppo_epochs)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.mini_batch_size <= 0:
            raise ValueError("mini_batch_size must be positive")


class DPPPOTrainer:
    """Minimal PPO trainer with manual per-example DP-SGD support."""

    def __init__(
        self,
        policy_model: torch.nn.Module,
        ref_model: torch.nn.Module,
        tokenizer,
        optimizer: torch.optim.Optimizer,
        config: DPPPOConfig,
    ) -> None:
        self.policy_model = policy_model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.config = config
        self.device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.policy_model.to(self.device)
        self.ref_model.to(self.device)
        self.ref_model.eval()
        for parameter in self.ref_model.parameters():
            parameter.requires_grad = False
        self._rng = random.Random(config.seed)

    def step(self, query_ids: Sequence[Sequence[int]], reward_fn: Callable[[Sequence[str]], Tensor]) -> Dict[str, float]:
        responses = self.generate_responses(query_ids)
        texts = [
            self.tokenizer.decode(list(query) + list(response), skip_special_tokens=True)
            for query, response in zip(query_ids, responses)
        ]
        scores = reward_fn(texts).to(self.device)
        model_inputs, mask = self.prepare_model_inputs(query_ids, responses)

        with torch.no_grad():
            old_logprobs, old_values = self.forward_logprobs_values(self.policy_model, model_inputs)
            ref_logprobs, _ = self.forward_logprobs_values(self.ref_model, model_inputs)
            rewards, non_score_rewards = compute_kl_rewards(
                scores=scores,
                logprobs=old_logprobs,
                ref_logprobs=ref_logprobs,
                mask=mask,
                kl_coef=self.config.kl_coef,
            )

        stats: Dict[str, float] = {}
        indices = list(range(len(query_ids)))
        for ppo_epoch in range(self.config.ppo_epochs):
            self._rng.shuffle(indices)
            for start in range(0, len(indices), self.config.mini_batch_size):
                mini_indices = indices[start : start + self.config.mini_batch_size]
                mini_inputs = _index_tensor_dict(model_inputs, mini_indices)
                mini_mask = mask.index_select(0, _index_tensor(mini_indices, self.device))
                new_logprobs, new_values = self.forward_logprobs_values(self.policy_model, mini_inputs)
                batch_index = _index_tensor(mini_indices, self.device)
                losses, mini_stats = ppo_sample_losses(
                    old_logprobs=old_logprobs.index_select(0, batch_index),
                    old_values=old_values.index_select(0, batch_index),
                    rewards=rewards.index_select(0, batch_index),
                    new_logprobs=new_logprobs,
                    new_values=new_values,
                    mask=mini_mask,
                    cliprange=self.config.cliprange,
                    cliprange_value=self.config.cliprange_value,
                    vf_coef=self.config.vf_coef,
                    gamma=self.config.gamma,
                    lam=self.config.lam,
                )
                if self.config.privacy_enabled:
                    dp_stats = manual_dp_sgd_step(
                        losses=list(losses),
                        parameters=trainable_parameters(self.policy_model),
                        optimizer=self.optimizer,
                        max_grad_norm=self.config.max_grad_norm,
                        noise_multiplier=self.config.noise_multiplier,
                    )
                    stats.update(dp_stats)
                else:
                    self.optimizer.zero_grad(set_to_none=True)
                    losses.mean().backward()
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                stats.update({key: float(value.detach().cpu()) for key, value in mini_stats.items()})

        stats["objective/score_mean"] = float(scores.mean().detach().cpu())
        stats["objective/non_score_reward_mean"] = float(non_score_rewards.mean().detach().cpu())
        stats["objective/response_tokens_mean"] = float(sum(len(item) for item in responses) / max(1, len(responses)))
        return stats

    def generate_responses(self, query_ids: Sequence[Sequence[int]]) -> List[List[int]]:
        responses: List[List[int]] = []
        pad_id = int(self.tokenizer.pad_token_id)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        self.policy_model.eval()
        with torch.no_grad():
            for query in query_ids:
                input_ids = torch.tensor([list(query)], dtype=torch.long, device=self.device)
                attention_mask = torch.ones_like(input_ids)
                output = self.policy_model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=self.config.max_new_tokens,
                    do_sample=True,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
                response = output[0, input_ids.shape[1] :].detach().cpu().tolist()
                if not response:
                    response = [eos_id if eos_id is not None else pad_id]
                responses.append([int(token_id) for token_id in response])
        self.policy_model.train()
        return responses

    def prepare_model_inputs(
        self,
        queries: Sequence[Sequence[int]],
        responses: Sequence[Sequence[int]],
    ) -> Tuple[dict[str, Tensor], Tensor]:
        sequences = [list(query) + list(response) for query, response in zip(queries, responses)]
        input_ids, attention_mask = right_pad_token_ids(sequences, int(self.tokenizer.pad_token_id))
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        mask = torch.zeros(input_ids.shape[0], max(input_ids.shape[1] - 1, 1), dtype=torch.long, device=self.device)
        for row, (query, response, sequence) in enumerate(zip(queries, responses, sequences)):
            row_mask = build_response_mask(
                sequence_length=len(sequence),
                query_length=len(query),
                response_length=len(response),
            ).to(self.device)
            mask[row, : row_mask.numel()] = row_mask
        return {"input_ids": input_ids, "attention_mask": attention_mask}, mask

    def forward_logprobs_values(self, model: torch.nn.Module, model_inputs: dict[str, Tensor]) -> Tuple[Tensor, Tensor]:
        output = model(**model_inputs)
        logits = output.logits if hasattr(output, "logits") else output[0]
        if hasattr(output, "values"):
            values = output.values
        elif hasattr(output, "value"):
            values = output.value
        else:
            values = torch.zeros(logits.shape[:-1], dtype=logits.dtype, device=logits.device)
        if values.ndim == 3 and values.shape[-1] == 1:
            values = values.squeeze(-1)
        token_logprobs = logprobs_from_logits(logits[:, :-1, :], model_inputs["input_ids"][:, 1:])
        return token_logprobs, values[:, :-1]


def _index_tensor(indices: Iterable[int], device: torch.device) -> Tensor:
    return torch.tensor(list(indices), dtype=torch.long, device=device)


def _index_tensor_dict(batch: dict[str, Tensor], indices: Iterable[int]) -> dict[str, Tensor]:
    index_tensor = _index_tensor(indices, next(iter(batch.values())).device)
    return {key: value.index_select(0, index_tensor) for key, value in batch.items()}
