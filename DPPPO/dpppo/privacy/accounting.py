from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional


def compute_sample_rate(batch_size: int, dataset_size: int, gradient_accumulation_steps: int = 1) -> float:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive")
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    return min(1.0, batch_size * gradient_accumulation_steps / dataset_size)


def default_delta(dataset_size: int) -> float:
    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive")
    return 1.0 / dataset_size


def compute_ppo_optimizer_steps(
    dataset_size: int,
    batch_size: int,
    mini_batch_size: int,
    ppo_epochs: int,
) -> int:
    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if mini_batch_size <= 0:
        raise ValueError("mini_batch_size must be positive")
    if ppo_epochs <= 0:
        raise ValueError("ppo_epochs must be positive")
    outer_batches = math.ceil(dataset_size / batch_size)
    minibatches_per_outer_batch = math.ceil(batch_size / mini_batch_size)
    return outer_batches * minibatches_per_outer_batch * ppo_epochs


@dataclass
class PrivacyReport:
    epsilon: Optional[float]
    delta: Optional[float]
    noise_multiplier: Optional[float]
    sample_rate: Optional[float]
    steps: int
    accountant: str

    def as_dict(self) -> dict[str, Optional[float] | int | str]:
        return asdict(self)


class PrivacyTracker:
    def __init__(self, noise_multiplier: float, sample_rate: float, delta: float, accountant: str = "prv"):
        self.noise_multiplier = noise_multiplier
        self.sample_rate = sample_rate
        self.delta = delta
        self.accountant_name = accountant
        self.steps = 0
        try:
            from opacus.accountants import create_accountant

            self.accountant = create_accountant(mechanism=accountant)
        except Exception as exc:
            raise RuntimeError(f"Could not create Opacus {accountant!r} accountant") from exc

    def step(self) -> None:
        self.accountant.step(noise_multiplier=self.noise_multiplier, sample_rate=self.sample_rate)
        self.steps += 1

    def epsilon(self) -> float:
        return float(self.accountant.get_epsilon(delta=self.delta))

    def report(self) -> PrivacyReport:
        return PrivacyReport(
            epsilon=self.epsilon() if self.steps else None,
            delta=self.delta,
            noise_multiplier=self.noise_multiplier,
            sample_rate=self.sample_rate,
            steps=self.steps,
            accountant=self.accountant_name,
        )


def estimate_noise_multiplier(
    target_epsilon: float,
    target_delta: float,
    sample_rate: float,
    steps: int,
    accountant: str = "prv",
) -> float:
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
    except Exception as exc:
        raise RuntimeError(
            "Could not estimate noise multiplier with Opacus. Set privacy.noise_multiplier explicitly."
        ) from exc
