"""Dataset utilities for Reddit TL;DR SFT, Reward Modeling, and GRPO training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple

import torch
from datasets import Dataset, load_dataset
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import PreTrainedTokenizerBase


@dataclass(frozen=True)
class CanonicalSample:
    """Canonical sample containing all fields needed across all stages."""

    prompt: str
    chosen: str
    rejected: str


@dataclass(frozen=True)
class SFTSample:
    """Supervised fine-tuning sample."""

    prompt: str
    chosen: str


@dataclass(frozen=True)
class RMSample:
    """Reward model preference sample."""

    prompt: str
    chosen: str
    rejected: str


@dataclass(frozen=True)
class GRPOSample:
    """GRPO sample that only contains prompt."""

    prompt: str


def format_prompt(
    prompt: str,
    tokenizer: PreTrainedTokenizerBase | None = None,
    max_length: int | None = None,
) -> str:
    """Format prompt and optionally truncate only post content to preserve instruction template."""
    prefix = "Summarize the following Reddit post.\n\nPost:\n"
    suffix = "\n\nTL;DR:"
    post_text = prompt.strip()

    # Keep the instruction scaffold intact; only truncate the post body if a token budget is provided.
    if tokenizer is not None and max_length is not None:
        prefix_len = len(tokenizer.encode(prefix, add_special_tokens=False))
        suffix_len = len(tokenizer.encode(suffix, add_special_tokens=False))
        post_budget = max(10, max_length - prefix_len - suffix_len)
        post_ids = tokenizer.encode(
            post_text,
            add_special_tokens=False,
            truncation=True,
            max_length=post_budget,
        )
        post_text = tokenizer.decode(post_ids, skip_special_tokens=True).strip()

    return prefix + post_text + suffix


def build_reward_texts(
    formatted_prompts: Sequence[str],
    decoded_sequences: Sequence[str],
) -> List[str]:
    """Build reward-model texts without applying the prompt template twice."""

    if len(formatted_prompts) != len(decoded_sequences):
        raise ValueError("formatted_prompts and decoded_sequences must have the same length.")

    texts: List[str] = []
    for prompt, sequence in zip(formatted_prompts, decoded_sequences):
        if sequence.startswith(prompt):
            completion = sequence[len(prompt) :].strip()
            texts.append(prompt + (" " + completion if completion else ""))
        else:
            # Tokenizer decode may normalize whitespace in the prompt.  The
            # decoded sequence is already the complete prompt+response text;
            # prepending the original prompt would duplicate sensitive input.
            texts.append(sequence.strip())
    return texts


def _text_from_summary_item(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in ("text", "summary", "content"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return ""


def _extract_prompt(row: Dict[str, Any]) -> str:
    for key in ("prompt", "post", "article", "input"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value

    info = row.get("info")
    if isinstance(info, dict):
        for key in ("post", "article", "text"):
            value = info.get(key)
            if isinstance(value, str) and value.strip():
                return value

    return ""


def _extract_preference_pair(row: Dict[str, Any]) -> Tuple[str, str]:
    chosen = row.get("chosen")
    rejected = row.get("rejected")
    if isinstance(chosen, str) and isinstance(rejected, str):
        if chosen.strip() and rejected.strip():
            return chosen, rejected

    summary_0 = row.get("summary_0")
    summary_1 = row.get("summary_1")
    if isinstance(summary_0, str) and isinstance(summary_1, str):
        choice = row.get("choice", 0)
        if choice in (0, 1):
            return (summary_0, summary_1) if choice == 0 else (summary_1, summary_0)

    summaries = row.get("summaries")
    choice = row.get("choice")
    if isinstance(summaries, list) and len(summaries) >= 2 and choice in (0, 1):
        left = _text_from_summary_item(summaries[0])
        right = _text_from_summary_item(summaries[1])
        if left and right:
            return (left, right) if choice == 0 else (right, left)

    return "", ""


def _select_dataset_split(raw: Any, split: str) -> Dataset:
    """Select a named split without silently falling back to training data."""

    if hasattr(raw, "keys"):
        available = list(raw.keys())
        if split not in available:
            raise ValueError(
                f"Dataset split '{split}' is unavailable. Available splits: {available}"
            )
        return raw[split]
    return raw


def load_canonical_feedback_dataset(
    dataset_name: str = "openai/summarize_from_feedback",
    config_name: str = "comparisons",
    split: str = "train",
) -> List[CanonicalSample]:
    """Load and normalize raw preference data into canonical samples.

    Only rows that can provide (prompt, chosen, rejected) are kept.
    """

    try:
        raw = load_dataset(dataset_name, config_name, trust_remote_code=True)
    except RuntimeError as err:
        msg = str(err)
        if "Dataset scripts are no longer supported" in msg:
            raise RuntimeError(
                "Failed to load script-based dataset with the current `datasets` version. "
                "This project needs `datasets<3` for `openai/summarize_from_feedback`.\n"
                "Please run: pip install 'datasets<3'\n"
                "Then re-run your training command."
            ) from err
        raise
    except ValueError as err:
        msg = str(err)
        if "Config name is missing" in msg:
            raise ValueError(
                "Dataset config is required for openai/summarize_from_feedback. "
                "Use config_name='comparisons' (for preference training) or 'axis'."
            ) from err
        raise
    ds = _select_dataset_split(raw, split)

    normalized: List[CanonicalSample] = []
    for row in ds:
        prompt = _extract_prompt(row)
        chosen, rejected = _extract_preference_pair(row)
        if not (prompt and chosen and rejected):
            continue
        normalized.append(
            CanonicalSample(
                prompt=prompt.strip(),
                chosen=chosen.strip(),
                rejected=rejected.strip(),
            )
        )
    return normalized


def strict_three_way_split(
    samples: Sequence[CanonicalSample],
    d1_ratio: float = 0.5,
    d2_ratio: float = 0.25,
    d3_ratio: float = 0.25,
    seed: int = 42,
) -> Tuple[List[SFTSample], List[RMSample], List[GRPOSample]]:
    """Strictly split canonical samples into non-overlapping D1/D2/D3."""

    total_ratio = d1_ratio + d2_ratio + d3_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError("d1_ratio + d2_ratio + d3_ratio must equal 1.0")

    n = len(samples)
    if n == 0:
        raise ValueError("No valid samples found after canonical normalization.")

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    shuffled = [samples[i] for i in perm]

    n_d1 = int(n * d1_ratio)
    n_d2 = int(n * d2_ratio)
    n_d3 = n - n_d1 - n_d2

    d1_raw = shuffled[:n_d1]
    d2_raw = shuffled[n_d1 : n_d1 + n_d2]
    d3_raw = shuffled[n_d1 + n_d2 : n_d1 + n_d2 + n_d3]

    d1 = [SFTSample(prompt=s.prompt, chosen=s.chosen) for s in d1_raw]
    d2 = [RMSample(prompt=s.prompt, chosen=s.chosen, rejected=s.rejected) for s in d2_raw]
    d3 = [GRPOSample(prompt=s.prompt) for s in d3_raw]
    return d1, d2, d3


class SFTDataset(TorchDataset):
    """PyTorch dataset for SFT samples."""

    def __init__(self, samples: Sequence[SFTSample]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> SFTSample:
        return self.samples[idx]


class RewardDataset(TorchDataset):
    """PyTorch dataset for preference data."""

    def __init__(self, samples: Sequence[RMSample]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> RMSample:
        return self.samples[idx]


class GRPODataset(TorchDataset):
    """PyTorch dataset for GRPO prompts."""

    def __init__(self, samples: Sequence[GRPOSample]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> GRPOSample:
        return self.samples[idx]


def _pad_sequences(
    sequences: List[List[int]], pad_id: int, pad_to_left: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(seq) for seq in sequences)
    input_ids: List[List[int]] = []
    attention_masks: List[List[int]] = []

    for seq in sequences:
        pad_len = max_len - len(seq)
        if pad_to_left:
            padded = [pad_id] * pad_len + seq
            attn = [0] * pad_len + [1] * len(seq)
        else:
            padded = seq + [pad_id] * pad_len
            attn = [1] * len(seq) + [0] * pad_len
        input_ids.append(padded)
        attention_masks.append(attn)

    return torch.tensor(input_ids, dtype=torch.long), torch.tensor(attention_masks, dtype=torch.long)


def build_sft_collate_fn(
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 768,
) -> Callable[[List[SFTSample]], Dict[str, torch.Tensor]]:
    """Build collate function for SFT with prompt label masking."""

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None

    def collate(batch: List[SFTSample]) -> Dict[str, torch.Tensor]:
        input_ids: List[List[int]] = []
        labels: List[List[int]] = []

        for item in batch:
            prompt_text = format_prompt(item.prompt)
            target_text = " " + item.chosen.strip()

            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            target_ids = tokenizer.encode(target_text, add_special_tokens=False)
            if eos_id is not None:
                target_ids = target_ids + [eos_id]

            ids = (prompt_ids + target_ids)[:max_length]
            lbl = ([-100] * len(prompt_ids) + target_ids)[:max_length]

            input_ids.append(ids)
            labels.append(lbl)

        padded_ids, attention_mask = _pad_sequences(input_ids, pad_id=pad_id)
        padded_labels, _ = _pad_sequences(labels, pad_id=-100)

        return {
            "input_ids": padded_ids,
            "attention_mask": attention_mask,
            "labels": padded_labels,
        }

    return collate


def build_reward_collate_fn(
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 768,
) -> Callable[[List[RMSample]], Dict[str, torch.Tensor]]:
    """Build collate function for reward model preference training."""

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    pad_id = int(tokenizer.pad_token_id)

    def encode_text(prompt: str, summary: str) -> List[int]:
        text = format_prompt(prompt) + " " + summary.strip()
        return tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=max_length)

    def collate(batch: List[RMSample]) -> Dict[str, torch.Tensor]:
        chosen_ids = [encode_text(item.prompt, item.chosen) for item in batch]
        rejected_ids = [encode_text(item.prompt, item.rejected) for item in batch]

        chosen_input_ids, chosen_attention_mask = _pad_sequences(chosen_ids, pad_id=pad_id)
        rejected_input_ids, rejected_attention_mask = _pad_sequences(rejected_ids, pad_id=pad_id)

        return {
            "chosen_input_ids": chosen_input_ids,
            "chosen_attention_mask": chosen_attention_mask,
            "rejected_input_ids": rejected_input_ids,
            "rejected_attention_mask": rejected_attention_mask,
        }

    return collate


def build_grpo_collate_fn(
    tokenizer: PreTrainedTokenizerBase,
    max_prompt_length: int = 512,
) -> Callable[[List[GRPOSample]], Dict[str, Any]]:
    """Build collate function for GRPO prompt-only data."""

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    pad_id = int(tokenizer.pad_token_id)

    def collate(batch: List[GRPOSample]) -> Dict[str, Any]:
        prompts = [format_prompt(item.prompt, tokenizer=tokenizer, max_length=max_prompt_length) for item in batch]
        ids = [
            tokenizer.encode(text, add_special_tokens=False)
            for text in prompts
        ]
        input_ids, attention_mask = _pad_sequences(ids, pad_id=pad_id, pad_to_left=True)
        return {
            "prompts": prompts,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    return collate


def create_dataloaders(
    d1: Sequence[SFTSample],
    d2: Sequence[RMSample],
    d3: Sequence[GRPOSample],
    tokenizer: PreTrainedTokenizerBase,
    sft_batch_size: int = 4,
    rm_batch_size: int = 4,
    grpo_batch_size: int = 2,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create dataloaders for all three training stages."""

    sft_loader = DataLoader(
        SFTDataset(d1),
        batch_size=sft_batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=build_sft_collate_fn(tokenizer),
    )
    rm_loader = DataLoader(
        RewardDataset(d2),
        batch_size=rm_batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=build_reward_collate_fn(tokenizer),
    )
    grpo_loader = DataLoader(
        GRPODataset(d3),
        batch_size=grpo_batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=build_grpo_collate_fn(tokenizer),
    )
    return sft_loader, rm_loader, grpo_loader
