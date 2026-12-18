"""Formal DP-Rank mechanism used by DP-Rank-GRPO.

The mechanism releases a full ranking.  The Gumbel scale therefore includes
the ``G - 1`` factor from the manuscript's full-ranking privacy theorem.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch


@dataclass(frozen=True)
class DPRankMetadata:
    """Public mechanism parameters safe to report in training logs."""

    group_size: int
    clip_bound: float
    delta_u: float
    epsilon: float
    noise_scale: float


def compute_gumbel_scale(
    group_size: int,
    relative_reward_clip: float,
    epsilon: float,
    legacy_reward_sensitivity: Optional[float] = None,
    noise_scale_override: float = 0.0,
) -> float:
    """Return the theorem-calibrated scale for releasing a full ranking."""

    if group_size < 2:
        raise ValueError("group_size must be >= 2 for DP-Rank.")
    if not math.isfinite(relative_reward_clip) or relative_reward_clip <= 0:
        raise ValueError("relative_reward_clip must be finite and > 0.")
    if math.isnan(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be > 0 or infinity for the non-private ablation.")
    if not math.isfinite(noise_scale_override) or noise_scale_override < 0:
        raise ValueError("dp_noise_scale must be finite and >= 0.")

    delta_u = 2.0 * float(relative_reward_clip)
    if legacy_reward_sensitivity is not None:
        if not math.isfinite(legacy_reward_sensitivity) or legacy_reward_sensitivity <= 0:
            raise ValueError("reward_sensitivity must be finite and > 0 when provided.")
        if not math.isclose(float(legacy_reward_sensitivity), delta_u, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                "reward_sensitivity must equal 2 * relative_reward_clip "
                f"(expected {delta_u}, got {legacy_reward_sensitivity})."
            )

    minimum_scale = (
        0.0
        if math.isinf(epsilon)
        else (2.0 * delta_u * float(group_size - 1)) / float(epsilon)
    )
    if noise_scale_override > 0:
        if noise_scale_override + 1e-12 < minimum_scale:
            raise ValueError(
                "dp_noise_scale is below the theorem-required full-ranking scale "
                f"({noise_scale_override} < {minimum_scale})."
            )
        return float(noise_scale_override)
    return float(minimum_scale)


def center_and_clip_rewards(
    rewards: torch.Tensor,
    batch_size: int,
    group_size: int,
    clip_bound: float,
) -> torch.Tensor:
    """Center scalar rewards within each prompt group and clip to ``[-C, C]``."""

    if rewards.numel() != batch_size * group_size:
        raise ValueError(
            "rewards size must equal batch_size * group_size "
            f"({rewards.numel()} != {batch_size} * {group_size})."
        )
    groups = rewards.reshape(batch_size, group_size)
    relative = groups - groups.mean(dim=1, keepdim=True)
    return torch.clamp(relative, min=-clip_bound, max=clip_bound)


def rank_noisy_utilities(noisy_utilities: torch.Tensor) -> torch.Tensor:
    """Return one-based ranks, where rank one is the largest utility."""

    order = torch.argsort(noisy_utilities, dim=1, descending=True)
    return torch.argsort(order, dim=1).to(noisy_utilities.dtype) + 1.0


def rank_to_advantages(ranks: torch.Tensor, group_size: int) -> torch.Tensor:
    """Map ranks to the manuscript's symmetric, zero-mean advantages."""

    return (float(group_size) - 2.0 * ranks + 1.0) / 2.0


def private_rank_advantages(
    rewards: torch.Tensor,
    batch_size: int,
    group_size: int,
    relative_reward_clip: float,
    epsilon: float,
    legacy_reward_sensitivity: Optional[float] = None,
    noise_scale_override: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, DPRankMetadata]:
    """Privatize grouped rewards and return only rank-based advantages."""

    noise_scale = compute_gumbel_scale(
        group_size=group_size,
        relative_reward_clip=relative_reward_clip,
        epsilon=epsilon,
        legacy_reward_sensitivity=legacy_reward_sensitivity,
        noise_scale_override=noise_scale_override,
    )
    relative = center_and_clip_rewards(
        rewards=rewards,
        batch_size=batch_size,
        group_size=group_size,
        clip_bound=relative_reward_clip,
    )

    if noise_scale == 0.0:
        noisy_utilities = relative
    else:
        uniform = torch.rand(
            relative.shape,
            dtype=relative.dtype,
            device=relative.device,
            generator=generator,
        ).clamp_(1e-8, 1.0 - 1e-8)
        gumbel = -torch.log(-torch.log(uniform))
        noisy_utilities = relative + noise_scale * gumbel

    ranks = rank_noisy_utilities(noisy_utilities)
    advantages = rank_to_advantages(ranks, group_size=group_size).reshape(-1)
    metadata = DPRankMetadata(
        group_size=group_size,
        clip_bound=float(relative_reward_clip),
        delta_u=2.0 * float(relative_reward_clip),
        epsilon=float(epsilon),
        noise_scale=float(noise_scale),
    )
    return advantages, metadata
