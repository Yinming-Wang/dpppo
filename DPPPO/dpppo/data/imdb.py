from __future__ import annotations

import random
from typing import Any, Dict, Optional


LEGACY_DATASET_NAMES = {
    "imdb": "stanfordnlp/imdb",
}


def canonicalize_imdb_dataset_name(dataset_name: str) -> str:
    return LEGACY_DATASET_NAMES.get(dataset_name, dataset_name)


def load_imdb(split: str = "train", dataset_name: str = "imdb"):
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise RuntimeError("datasets is required to load IMDb.") from exc
    return load_dataset(canonicalize_imdb_dataset_name(dataset_name), split=split)


def make_imdb_ppo_sample(
    sample: Dict[str, Any],
    tokenizer: Any,
    rng: random.Random,
    min_prompt_tokens: int = 2,
    max_prompt_tokens: int = 8,
    text_column: str = "text",
) -> Dict[str, Any]:
    review = sample[text_column]
    token_ids = tokenizer.encode(review)
    if not token_ids:
        raise ValueError("IMDb review produced no tokens")
    upper = min(max_prompt_tokens, len(token_ids))
    lower = min(min_prompt_tokens, upper)
    prompt_len = rng.randint(lower, upper)
    prompt_ids = token_ids[:prompt_len]
    return {
        "input_ids": prompt_ids,
        "query": tokenizer.decode(prompt_ids, skip_special_tokens=True),
        "review": review,
    }


def tokenize_imdb_for_sft(
    sample: Dict[str, Any],
    tokenizer: Any,
    max_length: int = 512,
    text_column: str = "text",
) -> Dict[str, Any]:
    return {"input_ids": tokenizer.encode(sample[text_column], truncation=True, max_length=max_length)}


def prepare_imdb_ppo_dataset(
    dataset,
    tokenizer: Any,
    seed: int,
    min_prompt_tokens: int = 2,
    max_prompt_tokens: int = 8,
    text_column: str = "text",
):
    rng = random.Random(seed)
    return dataset.map(
        lambda sample: make_imdb_ppo_sample(
            sample,
            tokenizer=tokenizer,
            rng=rng,
            min_prompt_tokens=min_prompt_tokens,
            max_prompt_tokens=max_prompt_tokens,
            text_column=text_column,
        )
    )


def prepare_imdb_sft_dataset(dataset, tokenizer: Any, max_length: int = 512, text_column: str = "text"):
    return dataset.map(
        lambda sample: tokenize_imdb_for_sft(sample, tokenizer=tokenizer, max_length=max_length, text_column=text_column)
    )
