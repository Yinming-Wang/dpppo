"""Training loop for reward model optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from reward.losses import bradley_terry_loss
from reward.modeling_reward import RewardModel


@dataclass(frozen=True)
class RewardTrainConfig:
    """Configuration for reward model training."""

    num_epochs: int = 1
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    log_every: int = 20


class RewardTrainer:
    """Trainer for reward model based on preference comparisons."""

    def __init__(
        self,
        model: RewardModel,
        optimizer: Optimizer,
        device: torch.device,
        cfg: RewardTrainConfig,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.cfg = cfg

    def _validate_reward_inputs(self, batch: Dict[str, torch.Tensor]) -> None:
        vocab_size = int(self.model.backbone.get_input_embeddings().num_embeddings)
        for key in ("chosen_input_ids", "rejected_input_ids"):
            ids = batch[key]
            min_id = int(ids.min().item())
            max_id = int(ids.max().item())
            if min_id < 0 or max_id >= vocab_size:
                raise ValueError(
                    f"[Reward] {key} out of range: min={min_id}, max={max_id}, vocab_size={vocab_size}"
                )

    def _move_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.to(self.device) for k, v in batch.items()}

    def train(self, train_loader: DataLoader) -> None:
        """Run full reward training loop."""
        self.model.train()
        global_step = 0

        for epoch in range(self.cfg.num_epochs):
            running_loss = 0.0
            self.optimizer.zero_grad(set_to_none=True)

            for step, batch in enumerate(train_loader, start=1):
                batch = self._move_batch(batch)
                self._validate_reward_inputs(batch)

                chosen_rewards = self.model(
                    input_ids=batch["chosen_input_ids"],
                    attention_mask=batch["chosen_attention_mask"],
                )
                rejected_rewards = self.model(
                    input_ids=batch["rejected_input_ids"],
                    attention_mask=batch["rejected_attention_mask"],
                )

                loss = bradley_terry_loss(chosen_rewards, rejected_rewards)
                loss = loss / self.cfg.grad_accum_steps
                loss.backward()

                if step % self.cfg.grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                running_loss += float(loss.item())

                if step % self.cfg.log_every == 0:
                    avg_loss = running_loss / step
                    print(
                        f"[Reward] epoch={epoch + 1} step={step} "
                        f"global_step={global_step} loss={avg_loss:.4f}"
                    )
