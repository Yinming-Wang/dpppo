"""Model loading helpers with optional LoRA and a small value head."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, List, Sequence

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class LoraSettings:
    r: int = 4
    alpha: int = 16
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj", "c_attn")


class CausalLMWithValueHead(nn.Module):
    """Wrap a causal LM with a scalar value head for PPO."""

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base_model = base_model
        hidden_size = _hidden_size(base_model.config)
        self.value_head = nn.Linear(hidden_size, 1)
        self.value_head.to(dtype=next(base_model.parameters()).dtype)

    @property
    def config(self):
        return self.base_model.config

    def forward(self, *args, **kwargs):
        kwargs["output_hidden_states"] = True
        kwargs["return_dict"] = True
        output = self.base_model(*args, **kwargs)
        values = self.value_head(output.hidden_states[-1]).squeeze(-1)
        return type("PolicyValueOutput", (), {"logits": output.logits, "values": values})()

    def generate(self, *args, **kwargs):
        return self.base_model.generate(*args, **kwargs)

    def save_pretrained(self, save_directory: str) -> None:
        os.makedirs(save_directory, exist_ok=True)
        self.base_model.save_pretrained(save_directory)
        torch.save(self.value_head.state_dict(), os.path.join(save_directory, "value_head.pt"))

    def gradient_checkpointing_enable(self) -> None:
        if hasattr(self.base_model, "gradient_checkpointing_enable"):
            self.base_model.gradient_checkpointing_enable()


def _hidden_size(config) -> int:
    for attr in ("hidden_size", "n_embd", "d_model"):
        value = getattr(config, attr, None)
        if value is not None:
            return int(value)
    raise ValueError("Could not infer hidden size for value head")


def load_tokenizer(model_name_or_path: str, local_files_only: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True, local_files_only=local_files_only)
    ensure_padding_token(tokenizer)
    return tokenizer


def ensure_padding_token(tokenizer) -> None:
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"


def load_causal_lm(
    model_name_or_path: str,
    torch_dtype: str = "auto",
    local_files_only: bool = False,
):
    dtype = resolve_torch_dtype(torch_dtype)
    if _is_adapter_dir(model_name_or_path):
        try:
            from peft import AutoPeftModelForCausalLM
        except ModuleNotFoundError as exc:
            raise RuntimeError("peft is required to load LoRA adapter checkpoints") from exc
        return AutoPeftModelForCausalLM.from_pretrained(
            model_name_or_path,
            is_trainable=True,
            torch_dtype=dtype,
            local_files_only=local_files_only,
        )
    return AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype,
        local_files_only=local_files_only,
    )


def load_reference_model(
    model_name_or_path: str,
    torch_dtype: str = "auto",
    local_files_only: bool = False,
):
    model = load_causal_lm(model_name_or_path, torch_dtype=torch_dtype, local_files_only=local_files_only)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def maybe_apply_lora(model, settings: LoraSettings | None):
    if settings is None:
        return model
    try:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    except ModuleNotFoundError as exc:
        raise RuntimeError("peft is required for LoRA training") from exc

    if isinstance(model, PeftModel) or getattr(model, "peft_config", None) is not None:
        return model

    targets = resolve_lora_targets(model, settings.target_modules)
    config = LoraConfig(
        r=settings.r,
        lora_alpha=settings.alpha,
        lora_dropout=settings.dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=targets,
    )
    return get_peft_model(model, config)


def resolve_lora_targets(model, requested: Iterable[str]) -> List[str]:
    available = {name.split(".")[-1] for name, _ in model.named_modules()}
    targets = [item for item in requested if item in available]
    if targets:
        return targets
    fallbacks = ["c_attn", "q_proj", "v_proj", "k_proj", "o_proj", "c_proj"]
    targets = [item for item in fallbacks if item in available]
    if not targets:
        raise ValueError("Could not infer LoRA target modules for this model")
    return targets


def align_tokenizer_and_model(tokenizer, model) -> None:
    embeddings = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if embeddings is None:
        return
    if int(embeddings.num_embeddings) != len(tokenizer):
        try:
            model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        except TypeError:
            model.resize_token_embeddings(len(tokenizer))


def set_trainable_lora_and_value_head(model: CausalLMWithValueHead) -> None:
    has_lora = any("lora_" in name for name, _ in model.named_parameters())
    for name, parameter in model.named_parameters():
        if has_lora:
            parameter.requires_grad = "lora_" in name or name.startswith("value_head.")
        else:
            parameter.requires_grad = True


def parse_target_modules(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def resolve_torch_dtype(name: str):
    if name == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32
    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported torch dtype: {name}")


def _is_adapter_dir(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "adapter_config.json"))
