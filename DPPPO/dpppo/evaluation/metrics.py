from __future__ import annotations

from typing import Iterable, Mapping

import torch


def reward_summary(rewards: Iterable[float] | torch.Tensor) -> dict[str, float]:
    tensor = torch.as_tensor(list(rewards) if not isinstance(rewards, torch.Tensor) else rewards, dtype=torch.float32)
    if tensor.numel() == 0:
        return {"mean_reward": 0.0, "std_reward": 0.0}
    return {
        "mean_reward": float(tensor.mean()),
        "std_reward": float(tensor.std(unbiased=False)),
    }


def rouge_summary(predictions: list[str], references: list[str]) -> Mapping[str, float]:
    try:
        import evaluate
    except ModuleNotFoundError:
        return {}
    metric = evaluate.load("rouge")
    return metric.compute(predictions=predictions, references=references)

