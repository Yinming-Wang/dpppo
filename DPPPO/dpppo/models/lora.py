from __future__ import annotations

from typing import Any, Iterable


def apply_lora(
    model: Any,
    rank: int = 4,
    alpha: int = 32,
    dropout: float = 0.0,
    target_modules: Iterable[str] = ("c_attn",),
    task_type: str = "CAUSAL_LM",
) -> Any:
    if rank <= 0:
        return model
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ModuleNotFoundError as exc:
        raise RuntimeError("peft is required for LoRA fine-tuning.") from exc

    task_type_value = getattr(TaskType, task_type, TaskType.CAUSAL_LM)
    peft_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type=task_type_value,
        target_modules=list(target_modules),
    )
    return get_peft_model(model, peft_config)


def trainable_parameter_summary(model: Any) -> dict[str, int]:
    trainable = 0
    total = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    return {"trainable": trainable, "total": total}

