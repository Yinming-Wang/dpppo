"""Small DP-SGD helpers used by the DP-PPO trainer."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable, List, Optional, Sequence

import torch


def validate_ppo_epochs(privacy_enabled: bool, ppo_epochs: int) -> None:
    """DP-PPO uses one PPO pass over each sampled batch."""

    if ppo_epochs <= 0:
        raise ValueError("ppo_epochs must be positive")
    if privacy_enabled and ppo_epochs != 1:
        raise ValueError("DPPPO requires ppo_epochs=1 when privacy is enabled")


def compute_sample_rate(batch_size: int, dataset_size: int) -> float:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive")
    return min(1.0, batch_size / dataset_size)


def compute_optimizer_steps(dataset_size: int, batch_size: int, mini_batch_size: int, ppo_epochs: int) -> int:
    """Count private optimizer steps as PPO minibatch updates."""

    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if mini_batch_size <= 0:
        raise ValueError("mini_batch_size must be positive")
    validate_ppo_epochs(False, ppo_epochs)
    outer_batches = math.ceil(dataset_size / batch_size)
    minibatches_per_outer_batch = math.ceil(batch_size / mini_batch_size)
    return outer_batches * minibatches_per_outer_batch * ppo_epochs


def trainable_parameters(module: torch.nn.Module) -> List[torch.nn.Parameter]:
    """Return parameters that require gradients."""

    return [parameter for parameter in module.parameters() if parameter.requires_grad]


def manual_dp_sgd_step(
    losses: Sequence[torch.Tensor],
    parameters: Sequence[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float,
    noise_multiplier: float,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """Apply one DP-SGD step from per-example losses.

    The implementation is intentionally simple: it backpropagates each sample loss,
    clips that sample gradient, sums clipped gradients, adds Gaussian noise, and
    applies the wrapped optimizer once.
    """

    if not losses:
        raise ValueError("losses must not be empty")
    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive")
    if noise_multiplier < 0:
        raise ValueError("noise_multiplier must be non-negative")

    params = [parameter for parameter in parameters if parameter.requires_grad]
    if not params:
        raise ValueError("No trainable parameters were provided")

    clipped_sums = [torch.zeros_like(parameter, memory_format=torch.preserve_format) for parameter in params]
    grad_norms: List[float] = []

    for index, loss in enumerate(losses):
        optimizer.zero_grad(set_to_none=True)
        loss.backward(retain_graph=index < len(losses) - 1)

        grads: List[Optional[torch.Tensor]] = []
        total_sq = torch.zeros((), dtype=torch.float32, device=params[0].device)
        for parameter in params:
            grad = parameter.grad.detach() if parameter.grad is not None else None
            grads.append(grad)
            if grad is not None:
                total_sq = total_sq + grad.float().pow(2).sum()

        grad_norm = float(torch.sqrt(total_sq).detach().cpu())
        grad_norms.append(grad_norm)
        clip_factor = min(1.0, max_grad_norm / (grad_norm + 1e-12))
        for buffer, grad in zip(clipped_sums, grads):
            if grad is not None:
                buffer.add_(grad, alpha=clip_factor)

    denom = float(len(losses))
    for parameter, clipped_sum in zip(params, clipped_sums):
        grad = clipped_sum
        if noise_multiplier > 0:
            std = noise_multiplier * max_grad_norm
            noise = _randn_like(parameter, generator=generator).mul_(std)
            grad = grad + noise
        parameter.grad = (grad / denom).to(dtype=parameter.dtype)

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    return {
        "dp/num_examples": float(len(losses)),
        "dp/grad_norm_mean": float(sum(grad_norms) / len(grad_norms)),
        "dp/grad_norm_max": float(max(grad_norms)),
        "dp/max_grad_norm": float(max_grad_norm),
        "dp/noise_multiplier": float(noise_multiplier),
    }


def _randn_like(parameter: torch.nn.Parameter, generator: torch.Generator | None = None) -> torch.Tensor:
    kwargs = {"device": parameter.device, "dtype": parameter.dtype}
    if generator is not None and parameter.device.type == "cpu":
        kwargs["generator"] = generator
    return torch.randn(parameter.shape, **kwargs)


@dataclass(frozen=True)
class PrivacyReport:
    epsilon: float | None
    delta: float
    noise_multiplier: float
    sample_rate: float
    steps: int
    accountant: str

    def as_dict(self) -> dict[str, float | int | str | None]:
        return asdict(self)


def estimate_epsilon(
    noise_multiplier: float,
    sample_rate: float,
    steps: int,
    delta: float,
    accountant: str = "rdp",
) -> float:
    """Estimate epsilon, preferring Opacus when it is installed."""

    if steps <= 0:
        return 0.0
    if noise_multiplier <= 0:
        return float("inf")
    if not 0 < sample_rate <= 1:
        raise ValueError("sample_rate must be in (0, 1]")
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")

    try:
        from opacus.accountants import create_accountant

        opacus_accountant = create_accountant(mechanism=accountant)
        for _ in range(steps):
            opacus_accountant.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)
        return float(opacus_accountant.get_epsilon(delta=delta))
    except Exception:
        return _fallback_rdp_epsilon(noise_multiplier, sample_rate, steps, delta)


def estimate_noise_multiplier(
    target_epsilon: float,
    target_delta: float,
    sample_rate: float,
    steps: int,
    accountant: str = "rdp",
) -> float:
    """Find a noise multiplier for a target epsilon, using Opacus when possible."""

    if target_epsilon <= 0:
        raise ValueError("target_epsilon must be positive")
    if steps <= 0:
        raise ValueError("steps must be positive")

    try:
        from opacus.accountants.utils import get_noise_multiplier

        return float(
            get_noise_multiplier(
                target_epsilon=target_epsilon,
                target_delta=target_delta,
                sample_rate=sample_rate,
                steps=steps,
                accountant=accountant,
            )
        )
    except Exception:
        low, high = 0.05, 1000.0
        for _ in range(80):
            mid = (low + high) / 2.0
            epsilon = _fallback_rdp_epsilon(mid, sample_rate, steps, target_delta)
            if epsilon > target_epsilon:
                low = mid
            else:
                high = mid
        return high


def make_privacy_report(
    noise_multiplier: float,
    batch_size: int,
    dataset_size: int,
    steps: int,
    delta: float,
    accountant: str = "rdp",
) -> PrivacyReport:
    sample_rate = compute_sample_rate(batch_size=batch_size, dataset_size=dataset_size)
    epsilon = estimate_epsilon(
        noise_multiplier=noise_multiplier,
        sample_rate=sample_rate,
        steps=steps,
        delta=delta,
        accountant=accountant,
    )
    return PrivacyReport(
        epsilon=epsilon,
        delta=delta,
        noise_multiplier=noise_multiplier,
        sample_rate=sample_rate,
        steps=steps,
        accountant=accountant,
    )


def _fallback_rdp_epsilon(noise_multiplier: float, sample_rate: float, steps: int, delta: float) -> float:
    orders = [1.25, 1.5, 2, 3, 4, 8, 16, 32, 64, 128, 256]
    epsilons = []
    for order in orders:
        rdp = steps * (sample_rate**2) * order / (2.0 * noise_multiplier**2)
        epsilons.append(rdp + math.log(1.0 / delta) / (order - 1.0))
    return float(min(epsilons))
