from __future__ import annotations

import pathlib
import sys
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from grpo.trainer import GRPOConfig  # noqa: E402


class RedditTrainerDPRankTests(unittest.TestCase):
    def test_default_config_enables_formal_dp_rank(self) -> None:
        cfg = GRPOConfig()
        self.assertTrue(cfg.dp_rank_enabled)
        self.assertEqual(cfg.effective_dp_noise_scale, 24.0)

    def test_trainer_routes_through_private_rank_mechanism(self) -> None:
        source = (PROJECT_ROOT / "grpo" / "trainer.py").read_text(encoding="utf-8")
        self.assertIn("private_rank_advantages(", source)
        self.assertNotIn("float(rewards.mean().item())", source)
        self.assertNotIn("float(rewards.std().item())", source)


if __name__ == "__main__":
    unittest.main()
