"""Utilities for loading HuggingFace models with optional LoRA adapters."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
from peft import AutoPeftModelForCausalLM, LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase


@dataclass(frozen=True)
class LoraHyperParams:
    """LoRA hyperparameters for causal language modeling."""

    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")


def get_device() -> torch.device:
    """Get default torch device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_tokenizer(model_name_or_path: str) -> PreTrainedTokenizerBase:
    """Load tokenizer and ensure padding token exists."""
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)

    # For decoder-only models, eos-as-pad can make attention mask ambiguous.
    # We force a dedicated pad token so generated eos tokens are not treated as padding.
    if tokenizer.pad_token_id is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
        tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    if tokenizer.pad_token_id is None or int(tokenizer.pad_token_id) < 0:
        raise ValueError(
            "Tokenizer has invalid pad_token_id. Please ensure eos/pad token is configured correctly."
        )
    # Decoder-only models should use left padding for batched generation.
    tokenizer.padding_side = "left"
    return tokenizer


def align_tokenizer_and_model_embeddings(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    """Ensure embedding table size matches tokenizer vocab size."""
    vocab_size = int(len(tokenizer))
    emb = model.get_input_embeddings()
    if emb is None or not hasattr(emb, "num_embeddings"):
        return
    model_vocab_size = int(emb.num_embeddings)
    if model_vocab_size != vocab_size:
        # mean_resizing=False avoids covariance-based init that can overflow in bf16.
        try:
            model.resize_token_embeddings(vocab_size, mean_resizing=False)
        except TypeError:
            # Backward compatibility for transformers versions without this kwarg.
            model.resize_token_embeddings(vocab_size)


def _resolve_lora_targets(
    model: PreTrainedModel,
    target_modules: Iterable[str],
) -> list[str]:
    available = set()
    for name, _ in model.named_modules():
        short = name.split(".")[-1]
        available.add(short)

    resolved = [name for name in target_modules if name in available]
    if not resolved:
        fallback = ["c_attn", "c_proj"]
        resolved = [name for name in fallback if name in available]
    if not resolved:
        raise ValueError("Could not infer LoRA target modules for current backbone.")
    return resolved


def _is_adapter_dir(model_name_or_path: str) -> bool:
    return os.path.isfile(os.path.join(model_name_or_path, "adapter_config.json"))


def load_causal_lm_with_lora(
    model_name_or_path: str,
    lora_cfg: Optional[LoraHyperParams] = None,
    torch_dtype: Optional[torch.dtype] = None,
) -> PreTrainedModel:
    """Load a causal LM and attach trainable LoRA adapters."""
    if _is_adapter_dir(model_name_or_path):
        model = AutoPeftModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            is_trainable=True,
        )
        return model

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=torch_dtype)

    # If an adapter checkpoint is already loaded, avoid wrapping with PEFT twice.
    if isinstance(model, PeftModel) or getattr(model, "peft_config", None) is not None:
        return model

    cfg = lora_cfg if lora_cfg is not None else LoraHyperParams()
    target_modules = _resolve_lora_targets(model, cfg.target_modules)

    peft_cfg = LoraConfig(
        r=cfg.r,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules,
    )

    model = get_peft_model(model, peft_cfg)
    return model


def load_reference_causal_lm(
    model_name_or_path: str,
    torch_dtype: Optional[torch.dtype] = None,
) -> PreTrainedModel:
    """Load a frozen reference policy model."""
    if _is_adapter_dir(model_name_or_path):
        model = AutoPeftModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            is_trainable=False,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=torch_dtype)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model
