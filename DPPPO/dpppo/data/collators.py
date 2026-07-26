from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch


@dataclass
class CausalLMCollator:
    tokenizer: Any
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    label_pad_token_id: int = -100

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        padded = self.tokenizer.pad(
            [{"input_ids": _to_list(item["input_ids"])} for item in features],
            padding=True,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        labels = padded["input_ids"].clone()
        if self.label_pad_token_id != getattr(self.tokenizer, "pad_token_id", None):
            labels[padded["attention_mask"] == 0] = self.label_pad_token_id
        padded["labels"] = labels
        padded["position_ids"] = _position_ids_like(padded["input_ids"])
        return padded


@dataclass
class PreferenceDataCollator:
    tokenizer: Any
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        chosen = self._pad_side(features, "chosen_input_ids")
        rejected = self._pad_side(features, "rejected_input_ids")
        return {
            "chosen_input_ids": chosen["input_ids"],
            "chosen_attention_mask": chosen["attention_mask"],
            "chosen_position_ids": _position_ids_like(chosen["input_ids"]),
            "rejected_input_ids": rejected["input_ids"],
            "rejected_attention_mask": rejected["attention_mask"],
            "rejected_position_ids": _position_ids_like(rejected["input_ids"]),
        }

    def _pad_side(self, features: List[Dict[str, Any]], key: str) -> Dict[str, torch.Tensor]:
        return self.tokenizer.pad(
            [{"input_ids": _to_list(item[key])} for item in features],
            padding=True,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )


def _position_ids_like(input_ids: torch.Tensor) -> torch.Tensor:
    return torch.arange(input_ids.shape[1], dtype=torch.long, device=input_ids.device).repeat(input_ids.shape[0], 1)


def _to_list(value: Any) -> List[int]:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return list(value)

