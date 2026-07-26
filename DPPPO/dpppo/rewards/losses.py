from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def preference_loss(chosen_rewards: Tensor, rejected_rewards: Tensor) -> Tensor:
    return -F.logsigmoid(chosen_rewards - rejected_rewards).mean()

