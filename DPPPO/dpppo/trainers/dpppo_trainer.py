from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from dpppo.privacy.validation import validate_private_ppo
from dpppo.trainers.ppo_math import compute_kl_rewards, logprobs_from_logits, ppo_loss
from dpppo.trainers.sft import _move_to_device


@dataclass
class DPPPOTrainerConfig:
    batch_size: int = 4096
    mini_batch_size: int = 256
    ppo_epochs: int = 1
    privacy_enabled: bool = True
    learning_rate: float = 3e-4
    kl_coef: float = 0.2
    gamma: float = 1.0
    lam: float = 0.95
    cliprange: float = 0.2
    cliprange_value: float = 0.2
    vf_coef: float = 0.1
    max_grad_norm: Optional[float] = None
    seed: int = 42
    device: Optional[str] = None

    def __post_init__(self) -> None:
        validate_private_ppo(self.privacy_enabled, self.ppo_epochs)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.mini_batch_size <= 0:
            raise ValueError("mini_batch_size must be positive")


def minibatch_indices(batch_size: int, mini_batch_size: int, seed: Optional[int] = None) -> List[List[int]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if mini_batch_size <= 0:
        raise ValueError("mini_batch_size must be positive")
    indices = list(range(batch_size))
    rng = random.Random(seed)
    rng.shuffle(indices)
    return [indices[start : start + mini_batch_size] for start in range(0, batch_size, mini_batch_size)]


class DPPPOTrainer:
    """Minimal PPO trainer whose optimizer can be wrapped by Opacus for DPPPO."""

    def __init__(
        self,
        model: torch.nn.Module,
        ref_model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        config: DPPPOTrainerConfig,
        monitor: Optional[Any] = None,
        privacy_tracker: Optional[Any] = None,
    ):
        self.model = model
        self.ref_model = ref_model
        self.optimizer = optimizer
        self.config = config
        self.monitor = monitor
        self.privacy_tracker = privacy_tracker
        self.device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.ref_model.to(self.device)
        self.ref_model.eval()

    def step(
        self,
        queries: Sequence[torch.Tensor],
        responses: Sequence[torch.Tensor],
        scores: torch.Tensor,
        step_id: int = 0,
    ) -> Dict[str, float]:
        queries = [item.to(self.device) for item in queries]
        responses = [item.to(self.device) for item in responses]
        scores = scores.to(self.device)
        model_inputs = self.prepare_model_inputs(queries, responses)

        with torch.no_grad():
            old_logprobs, old_values, mask = self.forward_logprobs_values(self.model, model_inputs, responses)
            ref_logprobs, _, _ = self.forward_logprobs_values(self.ref_model, model_inputs, responses)
            rewards, non_score_rewards = compute_kl_rewards(
                scores=scores,
                logprobs=old_logprobs,
                ref_logprobs=ref_logprobs,
                mask=mask,
                kl_coef=self.config.kl_coef,
            )

        stats_accumulator: Dict[str, float] = {}
        for ppo_epoch in range(self.config.ppo_epochs):
            for indices in minibatch_indices(len(responses), self.config.mini_batch_size, self.config.seed + ppo_epoch):
                mini_inputs = _index_batch(model_inputs, indices)
                mini_responses = [responses[index] for index in indices]
                new_logprobs, new_values, mini_mask = self.forward_logprobs_values(self.model, mini_inputs, mini_responses)
                batch_index = torch.tensor(indices, dtype=torch.long, device=self.device)
                policy_loss, value_loss, stats = ppo_loss(
                    old_logprobs=old_logprobs.index_select(0, batch_index),
                    values=old_values.index_select(0, batch_index),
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
                loss = policy_loss + value_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.config.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                if self.privacy_tracker is not None:
                    self.privacy_tracker.step()
                for key, value in stats.items():
                    stats_accumulator[key] = float(value.detach().cpu())

        stats_accumulator["objective/score_mean"] = float(scores.mean().detach().cpu())
        stats_accumulator["objective/non_score_reward_mean"] = float(non_score_rewards.mean().detach().cpu())
        if self.monitor is not None:
            self.monitor.log_step("ppo", step_id, metrics=stats_accumulator, samples=len(responses))
        return stats_accumulator

    def prepare_model_inputs(self, queries: Sequence[torch.Tensor], responses: Sequence[torch.Tensor]) -> Dict[str, torch.Tensor]:
        input_ids = [torch.cat([query, response], dim=0) for query, response in zip(queries, responses)]
        max_len = max(item.numel() for item in input_ids)
        batch = torch.full((len(input_ids), max_len), fill_value=0, dtype=torch.long, device=self.device)
        attention_mask = torch.zeros_like(batch)
        for row, ids in enumerate(input_ids):
            batch[row, : ids.numel()] = ids
            attention_mask[row, : ids.numel()] = 1
        return {"input_ids": batch, "attention_mask": attention_mask}

    def forward_logprobs_values(
        self,
        model: torch.nn.Module,
        model_inputs: Dict[str, torch.Tensor],
        responses: Sequence[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        output = model(**_move_to_device(model_inputs, self.device))
        logits, values = _extract_logits_values(output)
        token_logprobs = logprobs_from_logits(logits[:, :-1, :], model_inputs["input_ids"][:, 1:])
        values = values[:, :-1]
        masks = torch.zeros_like(token_logprobs, dtype=torch.long)
        for row, response in enumerate(responses):
            response_len = response.numel()
            end = int(model_inputs["attention_mask"][row].sum().item()) - 1
            start = max(end - response_len, 0)
            masks[row, start:end] = 1
        return token_logprobs * masks, values * masks, masks


def _extract_logits_values(output: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(output, tuple):
        logits = output[0]
        values = output[-1]
        return logits, values
    logits = output.logits if hasattr(output, "logits") else output[0]
    if hasattr(output, "value"):
        values = output.value
    elif hasattr(output, "values"):
        values = output.values
    elif isinstance(output, (tuple, list)) and len(output) >= 3:
        values = output[-1]
    else:
        values = torch.zeros(logits.shape[:-1], dtype=logits.dtype, device=logits.device)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values.squeeze(-1)
    return logits, values


def _index_batch(batch: Dict[str, torch.Tensor], indices: Iterable[int]) -> Dict[str, torch.Tensor]:
    index_tensor = torch.tensor(list(indices), dtype=torch.long, device=next(iter(batch.values())).device)
    return {key: value.index_select(0, index_tensor) for key, value in batch.items()}
