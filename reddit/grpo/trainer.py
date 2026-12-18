"""GRPO trainer implementation for Reddit TL;DR task."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Dict, List, Optional

import torch
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from data.dataset_utils import build_reward_texts
from grpo.dp_rank import compute_gumbel_scale, private_rank_advantages
from reward.modeling_reward import RewardModel


@dataclass(frozen=True)
class GRPOConfig:
    """Configuration for GRPO optimization."""

    num_epochs: int = 1
    group_size: int = 4
    max_new_tokens: int = 96
    temperature: float = 0.8
    top_p: float = 0.95
    clip_eps: float = 0.2
    kl_beta: float = 0.02
    reward_clip: float = 5.0
    advantage_clip: float = 5.0
    log_ratio_clip: float = 5.0
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    log_every: int = 10
    perf_every_steps: int = 100
    max_steps: int = 0
    save_every_steps: int = 0
    logprob_chunk_size: int = 1
    dp_rank_enabled: bool = True
    epsilon: float = 0.5
    reward_sensitivity: Optional[float] = None
    dp_noise_scale: float = 0.0
    relative_reward_clip: float = 1.0

    def __post_init__(self) -> None:
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0 for sampling.")
        if not (0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1].")
        if self.group_size < 2:
            raise ValueError("group_size must be >= 2.")
        if self.reward_clip <= 0:
            raise ValueError("reward_clip must be > 0.")
        if self.advantage_clip <= 0:
            raise ValueError("advantage_clip must be > 0.")
        if self.log_ratio_clip <= 0:
            raise ValueError("log_ratio_clip must be > 0.")
        if self.perf_every_steps <= 0:
            raise ValueError("perf_every_steps must be > 0.")
        if self.logprob_chunk_size <= 0:
            raise ValueError("logprob_chunk_size must be > 0.")
        if self.max_steps < 0:
            raise ValueError("max_steps must be >= 0.")
        if self.save_every_steps < 0:
            raise ValueError("save_every_steps must be >= 0.")
        if self.dp_rank_enabled:
            compute_gumbel_scale(
                group_size=self.group_size,
                relative_reward_clip=self.relative_reward_clip,
                epsilon=self.epsilon,
                legacy_reward_sensitivity=self.reward_sensitivity,
                noise_scale_override=self.dp_noise_scale,
            )

    @property
    def effective_dp_noise_scale(self) -> float:
        return compute_gumbel_scale(
            group_size=self.group_size,
            relative_reward_clip=self.relative_reward_clip,
            epsilon=self.epsilon,
            legacy_reward_sensitivity=self.reward_sensitivity,
            noise_scale_override=self.dp_noise_scale,
        )


class GRPOTrainer:
    """Standard GRPO trainer without a value model."""

    def __init__(
        self,
        policy_model: PreTrainedModel,
        ref_model: PreTrainedModel,
        reward_model: RewardModel,
        tokenizer: PreTrainedTokenizerBase,
        optimizer: Optimizer,
        device: torch.device,
        cfg: GRPOConfig,
    ) -> None:
        self.policy_model = policy_model
        self.ref_model = ref_model
        self.reward_model = reward_model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.device = device
        self.cfg = cfg

    @staticmethod
    def _validate_token_ids(stage: str, model: PreTrainedModel, input_ids: torch.Tensor) -> None:
        """Fail fast on out-of-vocab token ids before CUDA kernels run."""
        vocab_size = int(getattr(model.config, "vocab_size", 0) or 0)
        if vocab_size <= 0:
            return

        min_id = int(input_ids.min().item())
        max_id = int(input_ids.max().item())
        if min_id < 0 or max_id >= vocab_size:
            raise ValueError(
                f"[{stage}] token id out of range: min={min_id}, max={max_id}, "
                f"vocab_size={vocab_size}. Check tokenizer/model checkpoint compatibility."
            )

    @staticmethod
    def _validate_attention_mask(stage: str, attention_mask: torch.Tensor) -> None:
        if attention_mask.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool):
            raise ValueError(f"[{stage}] attention_mask has unexpected dtype: {attention_mask.dtype}")
        row_sums = attention_mask.long().sum(dim=1)
        if (row_sums == 0).any():
            bad_rows = torch.nonzero(row_sums == 0, as_tuple=False).view(-1)
            preview = bad_rows[:8].detach().cpu().tolist()
            raise ValueError(
                f"[{stage}] attention_mask contains all-zero rows, which can cause softmax NaN. rows={preview}"
            )

    @staticmethod
    def _validate_embedding_finite(stage: str, model: PreTrainedModel, input_ids: torch.Tensor) -> None:
        emb = model.get_input_embeddings()
        if emb is None:
            return
        with torch.no_grad():
            embeds = emb(input_ids)
        if not torch.isfinite(embeds).all():
            raise ValueError(f"[{stage}] embedding output contains NaN/Inf.")

    @staticmethod
    def _validate_model_finite(stage: str, model: PreTrainedModel) -> None:
        """Fail fast if model parameters already contain NaN/Inf."""
        for name, param in model.named_parameters():
            if not torch.isfinite(param).all():
                raise ValueError(f"[{stage}] parameter contains NaN/Inf: {name}")

    @staticmethod
    def _validate_tensor_finite(stage: str, tensor: torch.Tensor) -> None:
        if not torch.isfinite(tensor).all():
            finite = torch.isfinite(tensor)
            num_bad = int((~finite).sum().item())
            bad_vals = tensor[~finite]
            preview = bad_vals[:8].detach().cpu().tolist() if num_bad > 0 else []
            raise ValueError(
                f"[{stage}] tensor contains NaN/Inf. bad_count={num_bad}, preview={preview}"
            )

    def _compute_sequence_logprob(
        self,
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        response_start_positions: torch.Tensor,
    ) -> torch.Tensor:
        self._validate_token_ids("compute_logprob", model, input_ids)
        self._validate_attention_mask("compute_logprob", attention_mask)
        self._validate_embedding_finite("compute_logprob", model, input_ids)

        chunk_size = self.cfg.logprob_chunk_size
        chunks = []
        for start in range(0, input_ids.size(0), chunk_size):
            end = min(start + chunk_size, input_ids.size(0))
            args = (
                model,
                input_ids[start:end],
                attention_mask[start:end],
                response_start_positions[start:end],
            )
            if torch.is_grad_enabled():
                # Recompute the forward pass during backward to keep activation
                # memory small enough for GPT-2 Large on 8 GB GPUs.
                seq_logprobs = torch.utils.checkpoint.checkpoint(
                    self._sequence_logprob_chunk, *args, use_reentrant=False
                )
            else:
                seq_logprobs = self._sequence_logprob_chunk(*args)
            chunks.append(seq_logprobs)
        return torch.cat(chunks, dim=0)

    @staticmethod
    def _sequence_logprob_chunk(
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        response_start_positions: torch.Tensor,
    ) -> torch.Tensor:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        logits = outputs.logits[:, :-1, :].float()
        if not torch.isfinite(logits).all():
            bad_count = int((~torch.isfinite(logits)).sum().item())
            print(f"[WARN] Non-finite logits detected in compute_logprob; sanitizing. bad_count={bad_count}")
            logits = torch.nan_to_num(logits, nan=0.0, posinf=80.0, neginf=-80.0)
        logits = torch.clamp(logits, min=-80.0, max=80.0)
        target = input_ids[:, 1:]
        target_mask = attention_mask[:, 1:].float()

        token_logprobs = torch.log_softmax(logits, dim=-1).gather(
            dim=-1,
            index=target.unsqueeze(-1),
        ).squeeze(-1)

        seq_len = target.size(1)
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        response_mask = (pos >= response_start_positions.unsqueeze(1)).float()
        mask = target_mask * response_mask

        return (token_logprobs * mask).sum(dim=1)

    @torch.no_grad()
    def _sample_group(
        self,
        prompts: List[str],
    ) -> Dict[str, Any]:
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        prompt_ids = enc["input_ids"].to(self.device)
        prompt_mask = enc["attention_mask"].to(self.device)

        self._validate_token_ids("sample_group/prompt", self.policy_model, prompt_ids)

        generated = self.policy_model.generate(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            do_sample=True,
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p,
            remove_invalid_values=True,
            renormalize_logits=True,
            max_new_tokens=self.cfg.max_new_tokens,
            num_return_sequences=self.cfg.group_size,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        batch_size = prompt_ids.size(0)
        expanded_prompts = [p for p in prompts for _ in range(self.cfg.group_size)]
        # With left padding, completion starts right after the full prompt tensor width.
        response_start = int(prompt_ids.size(1) - 1)
        response_starts = torch.full(
            (batch_size * self.cfg.group_size,),
            response_start,
            device=prompt_ids.device,
            dtype=torch.long,
        )

        attn = (generated != self.tokenizer.pad_token_id).long()
        decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)

        return {
            "full_input_ids": generated,
            "full_attention_mask": attn,
            "response_starts": response_starts,
            "decoded": decoded,
            "expanded_prompts": expanded_prompts,
            "batch_size": batch_size,
        }

    @torch.no_grad()
    def _score_rewards(
        self,
        expanded_prompts: List[str],
        decoded_sequences: List[str],
    ) -> torch.Tensor:
        texts = build_reward_texts(expanded_prompts, decoded_sequences)
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=768,
        )
        reward_input_ids = enc["input_ids"].to(self.device)
        reward_attention_mask = enc["attention_mask"].to(self.device)
        self._validate_token_ids("score_rewards", self.reward_model.backbone, reward_input_ids)
        rewards = self.reward_model(
            input_ids=reward_input_ids,
            attention_mask=reward_attention_mask,
        )
        if not torch.isfinite(rewards).all():
            bad_count = int((~torch.isfinite(rewards)).sum().item())
            print(f"[WARN] Non-finite rewards detected; sanitizing. bad_count={bad_count}")
            rewards = torch.nan_to_num(rewards, nan=0.0, posinf=5.0, neginf=-5.0)

        rewards = torch.clamp(rewards, min=-self.cfg.reward_clip, max=self.cfg.reward_clip)
        return rewards

    def _group_advantages(self, rewards: torch.Tensor, batch_size: int) -> torch.Tensor:
        groups = rewards.view(batch_size, self.cfg.group_size)
        mean = groups.mean(dim=1, keepdim=True)
        std = groups.std(dim=1, keepdim=True)
        adv = (groups - mean) / (std + 1e-8)
        adv = torch.clamp(adv, min=-self.cfg.advantage_clip, max=self.cfg.advantage_clip)
        return adv.view(-1)

    def train(self, loader: DataLoader, save_dir: Optional[str] = None) -> None:
        """Run GRPO policy optimization."""
        if self.cfg.save_every_steps > 0 and not save_dir:
            raise ValueError("save_dir is required when save_every_steps > 0.")
        self._validate_model_finite("policy", self.policy_model)
        self._validate_model_finite("reference", self.ref_model)
        self._validate_model_finite("reward_backbone", self.reward_model.backbone)
        self._validate_model_finite("reward_value_head", self.reward_model)

        # Disable dropout to keep behavior/evaluation logprobs consistent and reduce KL jitter.
        self.policy_model.eval()
        self.ref_model.eval()
        self.reward_model.eval()
        if self.cfg.dp_rank_enabled:
            print(
                "[DP-RANK] "
                f"G={self.cfg.group_size} C={self.cfg.relative_reward_clip:g} "
                f"delta_u={2.0 * self.cfg.relative_reward_clip:g} "
                f"epsilon_per_invocation={self.cfg.epsilon:g} "
                f"gumbel_scale={self.cfg.effective_dp_noise_scale:g}. "
                "No total-training epsilon is claimed without a privacy accountant."
            )
        global_step = 0
        stop_training = False

        for epoch in range(self.cfg.num_epochs):
            running_loss = 0.0
            running_advantage_mean = 0.0
            running_advantage_std = 0.0
            running_kl = 0.0
            running_ratio_mean = 0.0
            running_ratio_std = 0.0
            running_clip_frac = 0.0
            self.optimizer.zero_grad(set_to_none=True)

            for step, batch in enumerate(loader, start=1):
                prompts: List[str] = batch["prompts"]

                sampled = self._sample_group(prompts)
                input_ids = sampled["full_input_ids"].to(self.device)
                attention_mask = sampled["full_attention_mask"].to(self.device)
                response_starts = sampled["response_starts"].to(self.device)

                with torch.no_grad():
                    rewards = self._score_rewards(sampled["expanded_prompts"], sampled["decoded"])
                    old_logp = self._compute_sequence_logprob(
                        self.policy_model,
                        input_ids,
                        attention_mask,
                        response_starts,
                    )

                if self.cfg.dp_rank_enabled:
                    advantages, _ = private_rank_advantages(
                        rewards=rewards,
                        batch_size=sampled["batch_size"],
                        group_size=self.cfg.group_size,
                        relative_reward_clip=self.cfg.relative_reward_clip,
                        epsilon=self.cfg.epsilon,
                        legacy_reward_sensitivity=self.cfg.reward_sensitivity,
                        noise_scale_override=self.cfg.dp_noise_scale,
                    )
                    advantages = advantages.to(self.device)
                else:
                    advantages = self._group_advantages(rewards, sampled["batch_size"]).to(self.device)

                new_logp = self._compute_sequence_logprob(
                    self.policy_model,
                    input_ids,
                    attention_mask,
                    response_starts,
                )
                log_ratio = torch.clamp(
                    new_logp - old_logp,
                    min=-self.cfg.log_ratio_clip,
                    max=self.cfg.log_ratio_clip,
                )
                ratio = torch.exp(log_ratio)

                unclipped = ratio * advantages
                clipped = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * advantages
                policy_obj = torch.min(unclipped, clipped).mean()

                with torch.no_grad():
                    ref_logp = self._compute_sequence_logprob(
                        self.ref_model,
                        input_ids,
                        attention_mask,
                        response_starts,
                    )
                kl_term = (new_logp - ref_logp).mean()

                loss = -policy_obj + self.cfg.kl_beta * kl_term
                loss = loss / self.cfg.grad_accum_steps
                loss.backward()

                with torch.no_grad():
                    step_advantage_mean = float(advantages.mean().item())
                    step_advantage_std = float(advantages.std().item())
                    step_ratio_mean = float(ratio.mean().item())
                    step_ratio_std = float(ratio.std().item())
                    step_clip_frac = float(
                        ((ratio > (1.0 + self.cfg.clip_eps)) | (ratio < (1.0 - self.cfg.clip_eps)))
                        .float()
                        .mean()
                        .item()
                    )
                    step_kl = float(kl_term.item())

                # Lightweight performance snapshot every N steps.
                if step % self.cfg.perf_every_steps == 0:
                    with torch.no_grad():
                        policy_value = float(policy_obj.item())
                        print(
                            "[GRPO-PERF] "
                            f"epoch={epoch + 1} step={step} global_step={global_step} "
                            f"advantage_mean={step_advantage_mean:.4f} advantage_std={step_advantage_std:.4f} "
                            f"policy_obj={policy_value:.4f} kl={step_kl:.4f} "
                            f"ratio_mean={step_ratio_mean:.4f} ratio_std={step_ratio_std:.4f} "
                            f"clip_frac={step_clip_frac:.4f}"
                        )

                if step % self.cfg.grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), self.cfg.max_grad_norm)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    global_step += 1

                    if self.cfg.save_every_steps > 0 and global_step % self.cfg.save_every_steps == 0:
                        checkpoint_dir = os.path.join(save_dir, f"checkpoint-step-{global_step}")
                        os.makedirs(checkpoint_dir, exist_ok=True)
                        self.policy_model.save_pretrained(checkpoint_dir)
                        self.tokenizer.save_pretrained(checkpoint_dir)
                        print(f"[GRPO] Saved intermediate checkpoint to {checkpoint_dir}", flush=True)

                    if self.cfg.max_steps > 0 and global_step >= self.cfg.max_steps:
                        print(
                            f"[GRPO] Reached max_steps={self.cfg.max_steps}. "
                            "Stopping training early as configured."
                        )
                        stop_training = True

                running_loss += float(loss.item())
                running_advantage_mean += step_advantage_mean
                running_advantage_std += step_advantage_std
                running_kl += step_kl
                running_ratio_mean += step_ratio_mean
                running_ratio_std += step_ratio_std
                running_clip_frac += step_clip_frac
                if step % self.cfg.log_every == 0:
                    avg_loss = running_loss / step
                    avg_advantage_mean = running_advantage_mean / step
                    avg_advantage_std = running_advantage_std / step
                    avg_kl = running_kl / step
                    avg_ratio_mean = running_ratio_mean / step
                    avg_ratio_std = running_ratio_std / step
                    avg_clip_frac = running_clip_frac / step
                    print(
                        f"[GRPO] epoch={epoch + 1} step={step} "
                        f"global_step={global_step} "
                        f"loss={avg_loss:.4f} "
                        f"mean_advantage={avg_advantage_mean:.4f} std_advantage={avg_advantage_std:.4f} "
                        f"mean_kl={avg_kl:.4f} "
                        f"mean_ratio={avg_ratio_mean:.4f} std_ratio={avg_ratio_std:.4f} "
                        f"mean_clip_frac={avg_clip_frac:.4f}"
                    )

                if stop_training:
                    break

            if stop_training:
                break
