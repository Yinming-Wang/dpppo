from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader

from dpppo.rewards.losses import preference_loss
from dpppo.trainers.sft import _infer_batch_size, _move_to_device


@dataclass
class RewardModelTrainerConfig:
    batch_size: int = 8
    learning_rate: float = 2e-4
    num_epochs: int = 1
    max_steps: int = -1
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 1
    private: bool = False
    noise_multiplier: float = 0.0
    max_grad_norm: float = 1.0
    target_delta: Optional[float] = None
    secure_rng: bool = False
    device: Optional[str] = None


class RewardModelTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        config: RewardModelTrainerConfig,
        train_dataset,
        data_collator: Any,
        monitor: Optional[Any] = None,
    ):
        self.model = model
        self.config = config
        self.train_dataset = train_dataset
        self.data_collator = data_collator
        self.monitor = monitor
        self.device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)

    def fit(self) -> Dict[str, float]:
        loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=self.data_collator,
        )
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        privacy_engine = None
        if self.config.private:
            from dpppo.privacy.opacus_utils import make_private

            self.model, optimizer, loader, privacy_engine = make_private(
                self.model,
                optimizer,
                loader,
                noise_multiplier=self.config.noise_multiplier,
                max_grad_norm=self.config.max_grad_norm,
                secure_rng=self.config.secure_rng,
            )

        self.model.train()
        global_step = 0
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for _epoch in range(self.config.num_epochs):
            for batch in loader:
                batch = _move_to_device(batch, self.device)
                chosen = _model_rewards(
                    self.model,
                    input_ids=batch["chosen_input_ids"],
                    attention_mask=batch["chosen_attention_mask"],
                    position_ids=batch.get("chosen_position_ids"),
                )
                rejected = _model_rewards(
                    self.model,
                    input_ids=batch["rejected_input_ids"],
                    attention_mask=batch["rejected_attention_mask"],
                    position_ids=batch.get("rejected_position_ids"),
                )
                loss = preference_loss(chosen, rejected) / self.config.gradient_accumulation_steps
                loss.backward()
                total_loss += float(loss.detach().cpu()) * self.config.gradient_accumulation_steps

                if (global_step + 1) % self.config.gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                global_step += 1
                if self.monitor is not None:
                    self.monitor.log_step(
                        "reward_model",
                        global_step,
                        metrics={"loss": float(loss.detach().cpu())},
                        samples=_infer_batch_size(batch),
                    )
                if self.config.max_steps > 0 and global_step >= self.config.max_steps:
                    return self._result(global_step, total_loss, privacy_engine)
        return self._result(global_step, total_loss, privacy_engine)

    def _result(self, global_step: int, total_loss: float, privacy_engine: Optional[Any]) -> Dict[str, float]:
        result: Dict[str, float] = {
            "global_step": global_step,
            "train_loss": total_loss / max(global_step, 1),
        }
        if privacy_engine is not None:
            try:
                delta = self.config.target_delta or 1 / max(len(self.train_dataset), 1)
                result["epsilon"] = float(privacy_engine.get_epsilon(delta=delta))
                result["delta"] = float(delta)
                result["noise_multiplier"] = float(self.config.noise_multiplier)
                result["max_grad_norm"] = float(self.config.max_grad_norm)
            except Exception:
                pass
        return result


def _model_rewards(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    output = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
    if hasattr(output, "logits"):
        logits = output.logits
    elif isinstance(output, (tuple, list)):
        logits = output[0]
    else:
        logits = output
    if logits.ndim == 1:
        logits = logits.unsqueeze(-1)
    return logits
