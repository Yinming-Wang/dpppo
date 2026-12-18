"""Loss functions used in reward model training."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def bradley_terry_loss(
    chosen_rewards: torch.Tensor,
    rejected_rewards: torch.Tensor,
) -> torch.Tensor:
    """Compute Bradley-Terry preference loss.

    Loss = -log(sigmoid(r_chosen - r_rejected))
    """
    logits = chosen_rewards - rejected_rewards
    return -F.logsigmoid(logits).mean()
