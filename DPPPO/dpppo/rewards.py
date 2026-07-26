"""Sentiment reward model for IMDb positive generation."""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

import torch
from torch import Tensor
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def normalize_label(label: str) -> str:
    return label.strip().lower().replace("_", "").replace("-", "").replace(" ", "")


def extract_positive_score(scores: Sequence[Mapping[str, object]], positive_label: str = "LABEL_2") -> float:
    """Extract the configured positive-class score from classifier outputs."""

    if not scores:
        raise ValueError("sentiment score list is empty")
    target = normalize_label(positive_label)
    normalized = [(normalize_label(str(item["label"])), float(item["score"])) for item in scores]
    for label, score in normalized:
        if label == target:
            return score
    for label, score in normalized:
        if "positive" in label or label == "pos":
            return score
    for label, score in normalized:
        if label == "label2":
            return score
    return normalized[-1][1]


def find_positive_label_index(id2label: Dict[int, str], positive_label: str = "LABEL_2") -> int:
    target = normalize_label(positive_label)
    for index, label in id2label.items():
        if normalize_label(str(label)) == target:
            return int(index)
    for index, label in id2label.items():
        normalized = normalize_label(str(label))
        if "positive" in normalized or normalized == "pos":
            return int(index)
    if 2 in id2label:
        return 2
    return int(max(id2label))


class SentimentReward:
    """Callable positive-sentiment reward using a public classifier."""

    def __init__(
        self,
        model_name: str = "cardiffnlp/twitter-roberta-base-sentiment",
        positive_label: str = "LABEL_2",
        max_length: int = 512,
        batch_size: int = 32,
        use_logits: bool = True,
        device: str | torch.device | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=dtype,
            local_files_only=local_files_only,
        )
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.model.eval()
        id2label = {int(key): str(value) for key, value in self.model.config.id2label.items()}
        self.positive_index = find_positive_label_index(id2label, positive_label=positive_label)
        self.max_length = max_length
        self.batch_size = batch_size
        self.use_logits = use_logits

    def __call__(self, texts: Sequence[str]) -> Tensor:
        rewards: List[float] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                logits = self.model(**encoded).logits.float()
                if self.use_logits:
                    score = logits[:, self.positive_index]
                else:
                    score = torch.softmax(logits, dim=-1)[:, self.positive_index]
                rewards.extend(score.detach().cpu().tolist())
        return torch.tensor(rewards, dtype=torch.float32)
