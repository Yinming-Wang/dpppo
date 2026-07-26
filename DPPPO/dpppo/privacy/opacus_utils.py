from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Optional, Tuple


def make_private(
    model: Any,
    optimizer: Any,
    data_loader: Any,
    noise_multiplier: float,
    max_grad_norm: float,
    secure_rng: bool = False,
    grad_sample_mode: Optional[str] = None,
) -> Tuple[Any, Any, Any, Any]:
    try:
        from opacus import PrivacyEngine
    except ModuleNotFoundError as exc:
        raise RuntimeError("Opacus is required for private training.") from exc

    privacy_engine = PrivacyEngine(secure_mode=secure_rng)
    kwargs = {
        "module": model,
        "optimizer": optimizer,
        "data_loader": data_loader,
        "noise_multiplier": noise_multiplier,
        "max_grad_norm": max_grad_norm,
    }
    if grad_sample_mode is not None:
        kwargs["grad_sample_mode"] = grad_sample_mode
    private_model, private_optimizer, private_loader = privacy_engine.make_private(**kwargs)
    return private_model, private_optimizer, private_loader, privacy_engine


def wrap_model_for_private_gradients(model: Any) -> Any:
    try:
        import opacus
    except ModuleNotFoundError as exc:
        raise RuntimeError("Opacus is required for private PPO training.") from exc
    return DPGradSampleModule(model)


def make_private_optimizer(
    optimizer: Any,
    noise_multiplier: float,
    max_grad_norm: float,
    expected_batch_size: int,
) -> Any:
    try:
        from opacus.optimizers import DPOptimizer
    except ModuleNotFoundError as exc:
        raise RuntimeError("Opacus is required for private PPO training.") from exc
    return DPOptimizer(
        optimizer=optimizer,
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
        expected_batch_size=expected_batch_size,
    )


class DPGradSampleModule(__import__("opacus").GradSampleModule):
    @contextmanager
    def no_sync(self):
        yield

    def generate(self, *args, **kwargs):
        return self._module.generate(*args, **kwargs)

