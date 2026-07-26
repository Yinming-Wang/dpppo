from __future__ import annotations

from typing import Any, Iterable, List, Mapping, Sequence

import torch


POSITIVE_LABELS = {"positive", "pos", "label_2", "5 stars", "4 stars"}


def extract_positive_score(scores: Sequence[Mapping[str, Any]]) -> float:
    if not scores:
        raise ValueError("sentiment score list is empty")
    normalized = [(str(item["label"]).lower(), float(item["score"])) for item in scores]
    for label, score in normalized:
        if label in POSITIVE_LABELS or "positive" in label:
            return score
    label2 = [score for label, score in normalized if label == "label_2"]
    if label2:
        return label2[0]
    return normalized[-1][1]


class SentimentReward:
    def __init__(
        self,
        model_name: str = "cardiffnlp/twitter-roberta-base-sentiment",
        device: int | str = -1,
        batch_size: int = 16,
    ):
        try:
            from transformers import pipeline
        except ModuleNotFoundError as exc:
            raise RuntimeError("transformers is required for sentiment rewards.") from exc
        self.pipeline = pipeline(
            "sentiment-analysis",
            model=model_name,
            device=device,
            top_k=None,
            function_to_apply="none",
            batch_size=batch_size,
        )

    def __call__(self, texts: Iterable[str]) -> torch.Tensor:
        outputs = self.pipeline(list(texts))
        rewards: List[float] = []
        for output in outputs:
            if output and isinstance(output[0], list):
                output = output[0]
            rewards.append(extract_positive_score(output))
        return torch.tensor(rewards, dtype=torch.float32)

