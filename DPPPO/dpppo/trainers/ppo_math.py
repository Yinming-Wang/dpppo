from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F


def masked_mean(values: Tensor, mask: Tensor, eps: float = 1e-8) -> Tensor:
    mask = mask.to(dtype=values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(eps)


def logprobs_from_logits(logits: Tensor, labels: Tensor) -> Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)


def compute_kl_rewards(
    scores: Tensor,
    logprobs: Tensor,
    ref_logprobs: Tensor,
    mask: Tensor,
    kl_coef: float,
) -> Tuple[Tensor, Tensor]:
    mask = mask.to(dtype=logprobs.dtype)
    non_score_rewards = -kl_coef * (logprobs - ref_logprobs) * mask
    rewards = non_score_rewards.clone()
    for row, score in enumerate(scores):
        active = torch.nonzero(mask[row], as_tuple=False).flatten()
        if active.numel() == 0:
            continue
        rewards[row, active[-1]] += score
    return rewards, non_score_rewards


def compute_advantages(
    values: Tensor,
    rewards: Tensor,
    mask: Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> Tuple[Tensor, Tensor]:
    mask = mask.to(dtype=values.dtype)
    values = values * mask
    rewards = rewards * mask
    last_gae_lam = torch.zeros(values.shape[0], dtype=values.dtype, device=values.device)
    advantages_reversed = []
    for t in reversed(range(rewards.shape[1])):
        next_values = values[:, t + 1] if t < rewards.shape[1] - 1 else 0.0
        delta = rewards[:, t] + gamma * next_values - values[:, t]
        last_gae_lam = delta + gamma * lam * last_gae_lam
        advantages_reversed.append(last_gae_lam)
    advantages = torch.stack(list(reversed(advantages_reversed)), dim=1) * mask
    returns = advantages + values
    active_advantages = advantages[mask.bool()]
    if active_advantages.numel() > 1:
        advantages = (advantages - active_advantages.mean()) / active_advantages.std(unbiased=False).clamp_min(1e-8)
        advantages = advantages * mask
    return advantages.detach(), returns.detach()


def ppo_loss(
    old_logprobs: Tensor,
    values: Tensor,
    rewards: Tensor,
    new_logprobs: Tensor,
    new_values: Tensor,
    mask: Tensor,
    cliprange: float = 0.2,
    cliprange_value: float = 0.2,
    vf_coef: float = 0.1,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
    mask = mask.to(dtype=new_logprobs.dtype)
    advantages, returns = compute_advantages(values, rewards, mask, gamma=gamma, lam=lam)

    ratio = torch.exp(new_logprobs - old_logprobs)
    policy_losses = -advantages * ratio
    policy_losses_clipped = -advantages * torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)
    policy_loss = masked_mean(torch.maximum(policy_losses, policy_losses_clipped), mask)

    value_pred_clipped = torch.clamp(new_values, values - cliprange_value, values + cliprange_value)
    value_losses = (new_values - returns) ** 2
    value_losses_clipped = (value_pred_clipped - returns) ** 2
    value_loss = 0.5 * masked_mean(torch.maximum(value_losses, value_losses_clipped), mask) * vf_coef

    approx_kl = 0.5 * masked_mean((new_logprobs - old_logprobs) ** 2, mask)
    clipfrac = masked_mean((policy_losses_clipped > policy_losses).to(mask.dtype), mask)
    stats = {
        "policy/loss": policy_loss.detach(),
        "policy/approx_kl": approx_kl.detach(),
        "policy/clipfrac": clipfrac.detach(),
        "value/loss": value_loss.detach(),
        "value/mean": masked_mean(new_values, mask).detach(),
        "returns/mean": masked_mean(returns, mask).detach(),
    }
    return policy_loss, value_loss, stats

