from __future__ import annotations

import copy
import os
from typing import Any, Optional


def _env_flag(name: str) -> bool:
    value = os.getenv(name)
    return value is not None and value.strip().lower() in {"1", "true", "yes", "on"}


def _from_pretrained_kwargs(cache_dir: Optional[str] = None, local_files_only: bool = False) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if local_files_only or _env_flag("HF_HUB_OFFLINE") or _env_flag("TRANSFORMERS_OFFLINE"):
        kwargs["local_files_only"] = True
    return kwargs


def load_tokenizer(
    model_name: str,
    tokenizer_name: Optional[str] = None,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
) -> Any:
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        raise RuntimeError("transformers is required to load tokenizers.") from exc
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name or model_name, **_from_pretrained_kwargs(cache_dir, local_files_only))
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm(model_name: str, cache_dir: Optional[str] = None, local_files_only: bool = False) -> Any:
    try:
        from transformers import AutoModelForCausalLM
    except ModuleNotFoundError as exc:
        raise RuntimeError("transformers is required to load language models.") from exc
    model = AutoModelForCausalLM.from_pretrained(model_name, **_from_pretrained_kwargs(cache_dir, local_files_only))
    if getattr(model.config, "pad_token_id", None) is None and getattr(model.config, "eos_token_id", None) is not None:
        model.config.pad_token_id = model.config.eos_token_id
    return model


def load_value_head_model(model_name: str, cache_dir: Optional[str] = None, local_files_only: bool = False) -> Any:
    try:
        from trl import AutoModelForCausalLMWithValueHead
    except ModuleNotFoundError as exc:
        raise RuntimeError("trl is required for PPO value-head models.") from exc
    return AutoModelForCausalLMWithValueHead.from_pretrained(model_name, **_from_pretrained_kwargs(cache_dir, local_files_only))


def load_reward_model(
    model_name: str,
    num_labels: int = 1,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
) -> Any:
    try:
        from transformers import AutoModelForSequenceClassification
    except ModuleNotFoundError as exc:
        raise RuntimeError("transformers is required to load reward models.") from exc
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        **_from_pretrained_kwargs(cache_dir, local_files_only),
    )
    if getattr(model.config, "pad_token_id", None) is None and getattr(model.config, "eos_token_id", None) is not None:
        model.config.pad_token_id = model.config.eos_token_id
    return model


def create_reference_model(model: Any) -> Any:
    try:
        from trl.models import create_reference_model as trl_create_reference_model

        return trl_create_reference_model(model)
    except Exception:
        reference = copy.deepcopy(model)
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
        return reference
