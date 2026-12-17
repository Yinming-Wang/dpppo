"""Reward model built from a causal LM backbone and a scalar value head."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from transformers import PreTrainedModel


class RewardModel(nn.Module):
    """Causal LM reward model with a trainable scalar value head.

    The reward for a sequence is computed from the hidden state of the
    last non-padding token.
    """

    def __init__(self, backbone: PreTrainedModel, hidden_size: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.value_head = nn.Linear(hidden_size, 1)

        emb = self.backbone.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            self.value_head = self.value_head.to(dtype=emb.weight.dtype)

    def _gpt2_transformer(self):
        model = self.backbone
        base = getattr(model, "base_model", None)
        if base is not None:
            inner = getattr(base, "model", None)
            if inner is not None:
                model = inner
        transformer = getattr(model, "transformer", None)
        return transformer if isinstance(transformer, nn.Module) else None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        position_ids = None
        if attention_mask is not None:
            # Derive position ids from the mask so left-padded batches (used by
            # generation) score identically to right-padded ones.  GPT-2-style
            # absolute position embeddings otherwise shift by the pad count.
            position_ids = attention_mask.long().cumsum(dim=1) - 1
            position_ids = position_ids.clamp(min=0)

        transformer = self._gpt2_transformer()
        if transformer is not None:
            # Skip the unused LM head (and its full-vocabulary logits) and the
            # per-layer hidden-state tuple; only the final hidden state is needed.
            outputs = transformer(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                return_dict=True,
            )
            hidden = outputs.last_hidden_state
        else:
            forward_kwargs = dict(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(dim=1) - 1
                position_ids = position_ids.clamp(min=0)
                try:
                    outputs = self.backbone(position_ids=position_ids, **forward_kwargs)
                except TypeError as exc:
                    if "position_ids" not in str(exc):
                        raise
                    outputs = self.backbone(**forward_kwargs)
            else:
                outputs = self.backbone(**forward_kwargs)
            hidden = outputs.hidden_states[-1]

        if attention_mask is None:
            last_indices = torch.full(
                (hidden.size(0),),
                hidden.size(1) - 1,
                device=hidden.device,
                dtype=torch.long,
            )
        else:
            # Select the last attended position by absolute index so the result
            # is correct for both left padding (generation) and right padding
            # (reward-model training/evaluation).
            positions = torch.arange(hidden.size(1), device=hidden.device).unsqueeze(0)
            attended_positions = torch.where(
                attention_mask.bool(),
                positions,
                torch.full_like(positions, -1),
            )
            last_indices = attended_positions.max(dim=1).values.clamp(min=0)

        batch_idx = torch.arange(hidden.size(0), device=hidden.device)
        last_hidden = hidden[batch_idx, last_indices, :]

        head_dtype = self.value_head.weight.dtype
        if last_hidden.dtype != head_dtype:
            last_hidden = last_hidden.to(head_dtype)

        rewards = self.value_head(last_hidden).squeeze(-1)
        return rewards


def infer_hidden_size(backbone: PreTrainedModel) -> int:
    """Infer hidden size from model config."""
    cfg = backbone.config
    for key in ("hidden_size", "n_embd", "d_model"):
        if hasattr(cfg, key):
            return int(getattr(cfg, key))
    raise ValueError("Could not infer hidden size from model config.")
