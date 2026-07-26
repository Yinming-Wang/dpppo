from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


@dataclass
class ModelConfig:
    name: str = "gpt2"
    tokenizer_name: Optional[str] = None
    reward_model_name: Optional[str] = None
    cache_dir: Optional[str] = None
    local_files_only: bool = False
    lora_rank: int = 4
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: tuple[str, ...] = ("c_attn",)
    use_lora: bool = True


@dataclass
class PrivacyConfig:
    enabled: bool = True
    target_epsilon: Optional[float] = 4.0
    target_delta: Optional[float] = None
    noise_multiplier: Optional[float] = None
    max_grad_norm: float = 1.0
    secure_rng: bool = False
    accountant: str = "prv"


@dataclass
class DataConfig:
    name: str = "imdb"
    split: str = "train"
    eval_split: str = "test"
    text_column: str = "text"
    summary_column: str = "summary"
    preference_split: str = "train"
    preference_fraction: float = 1.0
    max_length: int = 512
    prompt_min_tokens: int = 2
    prompt_max_tokens: int = 8
    split_ratios: Dict[str, float] = field(
        default_factory=lambda: {"sft": 0.5, "reward": 0.0, "ppo": 0.5}
    )


@dataclass
class TrainingConfig:
    seed: int = 42
    output_dir: str = "outputs"
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    num_train_epochs: int = 1
    max_steps: int = -1
    logging_steps: int = 10
    save_steps: int = 500
    fp16: bool = False
    bf16: bool = False


@dataclass
class PPOConfig:
    batch_size: int = 4096
    mini_batch_size: int = 256
    ppo_epochs: int = 1
    learning_rate: float = 3e-4
    kl_coef: float = 0.2
    gamma: float = 1.0
    lam: float = 0.95
    cliprange: float = 0.2
    cliprange_value: float = 0.2
    vf_coef: float = 0.1
    max_new_tokens: int = 16
    min_new_tokens: int = 4
    generation_batch_size: int = 256


@dataclass
class MonitoringConfig:
    enabled: bool = True
    log_gpu_memory: bool = True
    log_every_steps: int = 10
    metrics_dir: str = "metrics"


@dataclass
class ExperimentConfig:
    experiment_name: str = "dpppo"
    task: str = "imdb"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = _load_yaml_mapping(Path(path))
    return _build_dataclass(ExperimentConfig, raw)


def _load_yaml_mapping(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        loaded = yaml.safe_load(text) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected a mapping in {path}")
        return loaded
    except ModuleNotFoundError:
        return _minimal_yaml_load(text)


def _build_dataclass(cls: type, raw: Mapping[str, Any]):
    kwargs: Dict[str, Any] = {}
    for item in fields(cls):
        if item.name not in raw:
            continue
        value = raw[item.name]
        default_value = getattr(cls(), item.name)
        if hasattr(default_value, "__dataclass_fields__") and isinstance(value, Mapping):
            kwargs[item.name] = _build_dataclass(type(default_value), value)
        else:
            kwargs[item.name] = value
    return cls(**kwargs)


def _minimal_yaml_load(text: str) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    stack: list[tuple[int, Dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        key, sep, value = raw_line.strip().partition(":")
        if not sep:
            raise ValueError(f"Cannot parse YAML line: {raw_line!r}")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        current = stack[-1][1]
        if value.strip() == "":
            child: Dict[str, Any] = {}
            current[key] = child
            stack.append((indent, child))
        else:
            current[key] = _parse_scalar(value.strip())
    return root


def _parse_scalar(value: str) -> Any:
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none"}:
        return None
    try:
        if any(ch in value for ch in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value.strip("\"'")
