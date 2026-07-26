from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from dpppo.config import ExperimentConfig
from dpppo.monitoring.callbacks import NullRunMonitor, RunMonitor
from dpppo.models.lora import apply_lora
from dpppo.privacy.accounting import compute_sample_rate, default_delta, estimate_noise_multiplier


def output_dir(config: ExperimentConfig, stage: str) -> Path:
    path = Path(config.training.output_dir) / config.experiment_name / stage
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_monitor(config: ExperimentConfig):
    if not config.monitoring.enabled:
        return NullRunMonitor()
    return RunMonitor(
        output_dir=Path(config.training.output_dir) / config.experiment_name,
        metrics_dir=config.monitoring.metrics_dir,
        log_gpu_memory=config.monitoring.log_gpu_memory,
    )


def maybe_apply_lora(model: Any, config: ExperimentConfig, task_type: str = "CAUSAL_LM") -> Any:
    if not config.model.use_lora:
        return model
    return apply_lora(
        model,
        rank=config.model.lora_rank,
        alpha=config.model.lora_alpha,
        dropout=config.model.lora_dropout,
        target_modules=config.model.lora_targets,
        task_type=task_type,
    )


def resolve_noise_multiplier(config: ExperimentConfig, dataset_size: int, steps: int, batch_size: int) -> float:
    if not config.privacy.enabled:
        return 0.0
    if config.privacy.noise_multiplier is not None:
        return config.privacy.noise_multiplier
    if config.privacy.target_epsilon is None:
        raise ValueError("privacy.target_epsilon or privacy.noise_multiplier must be set for private training")
    delta = privacy_delta(config, dataset_size)
    sample_rate = compute_sample_rate(
        batch_size=batch_size,
        dataset_size=dataset_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
    )


def privacy_delta(config: ExperimentConfig, dataset_size: int) -> float:
    return config.privacy.target_delta or default_delta(dataset_size)


def privacy_report_extra(noise_multiplier: float, delta: float, max_grad_norm: float, prefix: str = "") -> dict[str, float]:
    return {
        f"{prefix}noise_multiplier": float(noise_multiplier),
        f"{prefix}delta": float(delta),
        f"{prefix}max_grad_norm": float(max_grad_norm),
    }
    return estimate_noise_multiplier(
        target_epsilon=config.privacy.target_epsilon,
        target_delta=delta,
        sample_rate=sample_rate,
        steps=steps,
        accountant=config.privacy.accountant,
    )


def save_model_and_tokenizer(model: Any, tokenizer: Any, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "_module"):
        model = model._module
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(path)
    elif hasattr(model, "pretrained_model") and hasattr(model.pretrained_model, "save_pretrained"):
        model.pretrained_model.save_pretrained(path)
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(path)


def generate_responses(model: Any, tokenizer: Any, query_tensors: list[torch.Tensor], max_new_tokens: int) -> list[torch.Tensor]:
    responses: list[torch.Tensor] = []
    generate_model = model._module if hasattr(model, "_module") else model
    device = next(generate_model.parameters()).device
    for query in query_tensors:
        output = generate_model.generate(
            input_ids=query.to(device).unsqueeze(0),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_k=0,
            top_p=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )
        responses.append(output[0, query.numel() :].detach().cpu())
    return responses
