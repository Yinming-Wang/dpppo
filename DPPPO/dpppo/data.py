"""Data utilities for the IMDb DP-PPO experiment."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Iterable, List, Sequence

import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class ImdbSplit:
    """Strict disjoint split used by the IMDb alignment pipeline."""

    d1_texts: List[str]
    d3_texts: List[str]


def canonical_dataset_name(dataset_name: str) -> str:
    """Keep the old short IMDb name working with newer Hugging Face datasets."""

    if dataset_name == "imdb":
        return "stanfordnlp/imdb"
    return dataset_name


def load_imdb_texts(
    dataset_name: str = "imdb",
    split: str = "train",
    text_column: str = "text",
) -> List[str]:
    """Load non-empty IMDb review texts from Hugging Face datasets."""

    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install datasets to load IMDb: pip install -r requirements.txt") from exc

    name = canonical_dataset_name(dataset_name)
    try:
        dataset = load_dataset(name, split=split)
    except Exception:
        if name == dataset_name:
            raise
        dataset = load_dataset(dataset_name, split=split)

    texts: List[str] = []
    for row in dataset:
        text = row.get(text_column) if isinstance(row, dict) else None
        if isinstance(text, str):
            stripped = text.strip()
            if stripped:
                texts.append(stripped)

    if not texts:
        raise ValueError(f"No text rows found in {dataset_name}:{split} column {text_column!r}")
    return texts


def split_imdb_texts(texts: Sequence[str], seed: int = 42, d1_ratio: float = 0.5) -> ImdbSplit:
    """Deterministically split texts into D1 for SFT and D3 for DP-PPO."""

    if not 0.0 < d1_ratio < 1.0:
        raise ValueError("d1_ratio must be between 0 and 1")
    cleaned = [item.strip() for item in texts if item and item.strip()]
    if len(cleaned) < 2:
        raise ValueError("At least two non-empty texts are required for a disjoint split")

    indices = list(range(len(cleaned)))
    random.Random(seed).shuffle(indices)
    split_at = max(1, min(len(cleaned) - 1, int(len(cleaned) * d1_ratio)))
    d1 = [cleaned[index] for index in indices[:split_at]]
    d3 = [cleaned[index] for index in indices[split_at:]]
    return ImdbSplit(d1_texts=d1, d3_texts=d3)


def make_prompt(
    text: str,
    tokenizer,
    min_prompt_tokens: int = 16,
    max_prompt_tokens: int = 30,
    randomize: bool = False,
    rng: random.Random | None = None,
) -> str:
    """Convert a review into a short prefix prompt."""

    if max_prompt_tokens <= 0:
        raise ValueError("max_prompt_tokens must be positive")
    if min_prompt_tokens <= 0:
        raise ValueError("min_prompt_tokens must be positive")

    token_ids = tokenizer.encode(
        text.strip(),
        add_special_tokens=False,
        truncation=True,
        max_length=max_prompt_tokens + 1,
    )
    if not token_ids:
        raise ValueError("Review produced no tokens")

    upper = min(max_prompt_tokens, len(token_ids))
    lower = min(max(1, min_prompt_tokens), upper)
    keep = (rng or random).randint(lower, upper) if randomize else upper
    prompt_ids = token_ids[:keep]
    return tokenizer.decode(prompt_ids, skip_special_tokens=True).strip()


def left_pad_token_ids(sequences: Sequence[Sequence[int]], pad_token_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad token id sequences for decoder-only batched generation."""

    if not sequences:
        raise ValueError("sequences must not be empty")
    max_len = max(len(item) for item in sequences)
    if max_len <= 0:
        raise ValueError("sequences must contain at least one token")

    input_ids: List[List[int]] = []
    attention_masks: List[List[int]] = []
    for item in sequences:
        ids = [int(token_id) for token_id in item]
        pad_len = max_len - len(ids)
        input_ids.append([pad_token_id] * pad_len + ids)
        attention_masks.append([0] * pad_len + [1] * len(ids))
    return torch.tensor(input_ids, dtype=torch.long), torch.tensor(attention_masks, dtype=torch.long)


def right_pad_token_ids(sequences: Sequence[Sequence[int]], pad_token_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad token id sequences for teacher-forced language-model training."""

    if not sequences:
        raise ValueError("sequences must not be empty")
    max_len = max(len(item) for item in sequences)
    if max_len <= 0:
        raise ValueError("sequences must contain at least one token")

    input_ids: List[List[int]] = []
    attention_masks: List[List[int]] = []
    for item in sequences:
        ids = [int(token_id) for token_id in item]
        pad_len = max_len - len(ids)
        input_ids.append(ids + [pad_token_id] * pad_len)
        attention_masks.append([1] * len(ids) + [0] * pad_len)
    return torch.tensor(input_ids, dtype=torch.long), torch.tensor(attention_masks, dtype=torch.long)


class SFTTextDataset(Dataset):
    """Tokenized D1 texts for causal LM supervised fine-tuning."""

    def __init__(self, texts: Sequence[str], tokenizer, max_length: int = 512) -> None:
        self.texts = list(texts)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, List[int]]:
        token_ids = self.tokenizer.encode(
            self.texts[index],
            add_special_tokens=False,
            truncation=True,
            max_length=max(1, self.max_length - 1),
        )
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_id is not None:
            token_ids = token_ids + [int(eos_id)]
        if not token_ids:
            raise ValueError("SFT sample produced no tokens")
        return {"input_ids": token_ids[: self.max_length]}


class PromptDataset(Dataset):
    """Tokenized D3 review prefixes for DP-PPO."""

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer,
        min_prompt_tokens: int = 16,
        max_prompt_tokens: int = 30,
        randomize: bool = False,
        seed: int = 42,
    ) -> None:
        rng = random.Random(seed)
        self.prompts = [
            make_prompt(
                text,
                tokenizer,
                min_prompt_tokens=min_prompt_tokens,
                max_prompt_tokens=max_prompt_tokens,
                randomize=randomize,
                rng=rng,
            )
            for text in texts
        ]
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, index: int) -> dict[str, object]:
        prompt = self.prompts[index]
        return {
            "prompt": prompt,
            "input_ids": self.tokenizer.encode(prompt, add_special_tokens=False),
        }


def make_sft_collate(tokenizer, max_length: int = 512) -> Callable[[Sequence[dict]], dict[str, torch.Tensor]]:
    """Create a right-padding collator with labels masked on padding."""

    pad_token_id = int(tokenizer.pad_token_id)

    def collate(features: Sequence[dict]) -> dict[str, torch.Tensor]:
        sequences = [item["input_ids"][:max_length] for item in features]
        input_ids, attention_mask = right_pad_token_ids(sequences, pad_token_id)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    return collate


def make_prompt_collate(tokenizer) -> Callable[[Sequence[dict]], dict[str, object]]:
    """Create a collator that preserves prompt strings and token ids."""

    del tokenizer

    def collate(features: Sequence[dict]) -> dict[str, object]:
        return {
            "prompts": [str(item["prompt"]) for item in features],
            "input_ids": [list(item["input_ids"]) for item in features],
        }

    return collate


def take_first(items: Iterable[str], max_items: int | None) -> List[str]:
    """Return at most max_items examples without materializing extra transforms."""

    if max_items is None or max_items <= 0:
        return list(items)
    out: List[str] = []
    for item in items:
        out.append(item)
        if len(out) >= max_items:
            break
    return out
