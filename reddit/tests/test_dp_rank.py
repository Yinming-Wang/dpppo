from __future__ import annotations

import math
import pathlib
import sys
import unittest

import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from grpo.dp_rank import (  # noqa: E402
    center_and_clip_rewards,
    compute_gumbel_scale,
    private_rank_advantages,
    rank_noisy_utilities,
    rank_to_advantages,
)


class DPRankMechanismTests(unittest.TestCase):
    def test_full_ranking_scale_matches_theorem(self) -> None:
        scale = compute_gumbel_scale(
            group_size=4,
            relative_reward_clip=1.0,
            epsilon=0.5,
        )
        self.assertEqual(scale, 24.0)

    def test_infinite_epsilon_is_non_private_zero_noise_ablation(self) -> None:
        scale = compute_gumbel_scale(
            group_size=4,
            relative_reward_clip=1.0,
            epsilon=math.inf,
        )
        self.assertEqual(scale, 0.0)

    def test_legacy_sensitivity_must_equal_two_times_clip_bound(self) -> None:
        with self.assertRaisesRegex(ValueError, r"2 \* relative_reward_clip"):
            compute_gumbel_scale(
                group_size=4,
                relative_reward_clip=1.0,
                epsilon=1.0,
                legacy_reward_sensitivity=1.0,
            )

    def test_manual_scale_cannot_undercut_theorem(self) -> None:
        with self.assertRaisesRegex(ValueError, "below the theorem-required"):
            compute_gumbel_scale(
                group_size=4,
                relative_reward_clip=1.0,
                epsilon=1.0,
                noise_scale_override=11.0,
            )

    def test_center_and_clip_is_group_local(self) -> None:
        rewards = torch.tensor([0.0, 10.0, -10.0, 0.0])
        relative = center_and_clip_rewards(
            rewards,
            batch_size=1,
            group_size=4,
            clip_bound=1.0,
        )
        torch.testing.assert_close(relative, torch.tensor([[0.0, 1.0, -1.0, 0.0]]))

    def test_ranking_and_symmetric_advantages(self) -> None:
        utilities = torch.tensor([[1.0, 3.0, 2.0, 0.0]])
        ranks = rank_noisy_utilities(utilities)
        torch.testing.assert_close(ranks, torch.tensor([[3.0, 1.0, 2.0, 4.0]]))

        advantages = rank_to_advantages(ranks, group_size=4)
        torch.testing.assert_close(advantages, torch.tensor([[-0.5, 1.5, 0.5, -1.5]]))
        self.assertAlmostEqual(float(advantages.mean().item()), 0.0)

    def test_odd_group_advantages_are_symmetric(self) -> None:
        ranks = torch.tensor([[1.0, 2.0, 3.0]])
        advantages = rank_to_advantages(ranks, group_size=3)
        torch.testing.assert_close(advantages, torch.tensor([[1.0, 0.0, -1.0]]))

    def test_private_rank_without_noise_uses_only_rank(self) -> None:
        rewards = torch.tensor([1.0, 3.0, 2.0, 0.0])
        advantages, metadata = private_rank_advantages(
            rewards,
            batch_size=1,
            group_size=4,
            relative_reward_clip=10.0,
            epsilon=math.inf,
        )
        torch.testing.assert_close(advantages, torch.tensor([-0.5, 1.5, 0.5, -1.5]))
        self.assertEqual(metadata.noise_scale, 0.0)
        self.assertEqual(metadata.delta_u, 20.0)

    def test_group_size_below_two_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "group_size must be >= 2"):
            compute_gumbel_scale(
                group_size=1,
                relative_reward_clip=1.0,
                epsilon=1.0,
            )


if __name__ == "__main__":
    unittest.main()
