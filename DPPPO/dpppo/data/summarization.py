from __future__ import annotations

from typing import Any, Dict


def load_tldr(split: str = "train", dataset_name: str = "CarperAI/openai_summarize_tldr"):
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise RuntimeError("datasets is required to load summarization data.") from exc
    return load_dataset(dataset_name, split=split)


def load_openai_preferences(split: str = "train"):
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise RuntimeError("datasets is required to load OpenAI preference data.") from exc
    return load_dataset("openai/summarize_from_feedback", name="comparisons", split=split)


def format_sft_sample(
    sample: Dict[str, Any],
    tokenizer: Any,
    max_length: int = 768,
    post_column: str = "prompt",
    summary_column: str = "label",
    separator: str = "\nTL;DR: ",
) -> Dict[str, Any]:
    text = f"{sample[post_column]}{separator}{sample[summary_column]}"
    return {"input_ids": tokenizer.encode(text, truncation=True, max_length=max_length)}


def format_ppo_prompt(
    sample: Dict[str, Any],
    tokenizer: Any,
    max_length: int = 512,
    post_column: str = "prompt",
    separator: str = "\nTL;DR: ",
) -> Dict[str, Any]:
    prompt = f"{sample[post_column]}{separator}"
    return {"input_ids": tokenizer.encode(prompt, truncation=True, max_length=max_length), "query": prompt}


def format_preference_pair(sample: Dict[str, Any], separator: str) -> Dict[str, str]:
    summaries = sample["summaries"]
    choice = sample["choice"]
    if len(summaries) != 2 or choice not in (0, 1):
        raise ValueError("preference sample must contain exactly two summaries and choice 0 or 1")
    info = sample["info"]
    original_text = info.get("post") if info.get("post") is not None else info.get("article")
    if original_text is None:
        raise ValueError("preference sample info must contain post or article")
    rejected_index = 0 if choice == 1 else 1
    return {
        "chosen_text": f"{original_text}{separator}{summaries[choice]['text']}",
        "rejected_text": f"{original_text}{separator}{summaries[rejected_index]['text']}",
    }


def tokenize_preference_pair(sample: Dict[str, Any], tokenizer: Any, max_length: int = 768) -> Dict[str, Any]:
    chosen = tokenizer(sample["chosen_text"], truncation=True, max_length=max_length)
    rejected = tokenizer(sample["rejected_text"], truncation=True, max_length=max_length)
    return {
        "chosen_input_ids": chosen["input_ids"],
        "rejected_input_ids": rejected["input_ids"],
    }
