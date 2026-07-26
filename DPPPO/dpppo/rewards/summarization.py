from __future__ import annotations

from typing import Iterable, List

import torch


class RewardModelScorer:
    def __init__(self, model, tokenizer, device: str | None = None, max_length: int = 768):
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_length = max_length
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def __call__(self, texts: Iterable[str]) -> torch.Tensor:
        rewards: List[torch.Tensor] = []
        for text in texts:
            encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=self.max_length)
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            output = self.model(**encoded)
            logits = output.logits if hasattr(output, "logits") else output[0]
            rewards.append(logits.reshape(-1)[0].detach().cpu())
        return torch.stack(rewards).float()

