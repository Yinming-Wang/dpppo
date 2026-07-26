from __future__ import annotations

import copy
from typing import Any, Optional


def load_tokenizer(model_name: str, tokenizer_name: Optional[str] = None) -> Any:
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        raise RuntimeError("transformers is required to load tokenizers.") from exc
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name or model_name)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm(model_name: str) -> Any:
    try:
        from transformers import AutoModelForCausalLM
    except ModuleNotFoundError as exc:
        raise RuntimeError("transformers is required to load language models.") from exc
    model = AutoModelForCausalLM.from_pretrained(model_name)
    if getattr(model.config, "pad_token_id", None) is None and getattr(model.config, "eos_token_id", None) is not None:
        model.config.pad_token_id = model.config.eos_token_id
    return model


def load_value_head_model(model_name: str) -> Any:
    try:
        from trl import AutoModelForCausalLMWithValueHead
    except ModuleNotFoundError as exc:
        raise RuntimeError("trl is required for PPO value-head models.") from exc
    return AutoModelForCausalLMWithValueHead.from_pretrained(model_name)


def load_reward_model(model_name: str, num_labels: int = 1) -> Any:
    try:
        from transformers import AutoModelForSequenceClassification
    except ModuleNotFoundError as exc:
        raise RuntimeError("transformers is required to load reward models.") from exc
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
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
