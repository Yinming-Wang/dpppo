import json
import math
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class DataSplitTests(unittest.TestCase):
    def test_split_indices_are_deterministic_and_disjoint(self):
        from dpppo.data.splits import split_indices

        first = split_indices(100, {"sft": 0.5, "reward": 0.2, "ppo": 0.3}, seed=7)
        second = split_indices(100, {"sft": 0.5, "reward": 0.2, "ppo": 0.3}, seed=7)

        self.assertEqual(first, second)
        self.assertEqual(len(first["sft"]), 50)
        self.assertEqual(len(first["reward"]), 20)
        self.assertEqual(len(first["ppo"]), 30)

        combined = first["sft"] + first["reward"] + first["ppo"]
        self.assertEqual(sorted(combined), list(range(100)))
        self.assertEqual(len(combined), len(set(combined)))

    def test_split_indices_reject_invalid_ratios(self):
        from dpppo.data.splits import split_indices

        with self.assertRaises(ValueError):
            split_indices(10, {"sft": 0.6, "ppo": 0.6}, seed=0)


class RewardLossTests(unittest.TestCase):
    def test_preference_loss_matches_pairwise_logsigmoid_objective(self):
        from dpppo.rewards.losses import preference_loss

        chosen = torch.tensor([[2.0], [0.0]])
        rejected = torch.tensor([[0.0], [0.0]])

        loss = preference_loss(chosen, rejected)
        expected = -torch.nn.functional.logsigmoid(
            torch.tensor([[2.0], [0.0]])
        ).mean()

        self.assertTrue(torch.allclose(loss, expected))


class PPOMathTests(unittest.TestCase):
    def test_compute_kl_rewards_adds_terminal_score_to_kl_penalty(self):
        from dpppo.trainers.ppo_math import compute_kl_rewards

        scores = torch.tensor([1.0, -0.5])
        logprobs = torch.tensor([[0.2, 0.3, 0.4], [0.1, 0.0, -0.1]])
        ref_logprobs = torch.tensor([[0.1, 0.1, 0.1], [0.0, 0.0, 0.0]])
        mask = torch.tensor([[1, 1, 0], [1, 1, 1]])

        rewards, non_score = compute_kl_rewards(scores, logprobs, ref_logprobs, mask, kl_coef=0.2)

        expected_non_score = -0.2 * (logprobs - ref_logprobs) * mask
        expected_rewards = expected_non_score.clone()
        expected_rewards[0, 1] += 1.0
        expected_rewards[1, 2] += -0.5

        self.assertTrue(torch.allclose(non_score, expected_non_score))
        self.assertTrue(torch.allclose(rewards, expected_rewards))

    def test_ppo_loss_returns_scalar_losses_and_stats(self):
        from dpppo.trainers.ppo_math import ppo_loss

        old_logprobs = torch.tensor([[0.0, -0.1], [-0.2, -0.3]])
        logprobs = torch.tensor([[0.05, -0.05], [-0.25, -0.2]])
        old_values = torch.zeros(2, 2)
        values = torch.full((2, 2), 0.1)
        rewards = torch.tensor([[1.0, 0.2], [0.1, -0.1]])
        mask = torch.tensor([[1, 1], [1, 0]])

        policy_loss, value_loss, stats = ppo_loss(
            old_logprobs=old_logprobs,
            values=old_values,
            rewards=rewards,
            new_logprobs=logprobs,
            new_values=values,
            mask=mask,
            cliprange=0.2,
            cliprange_value=0.2,
            vf_coef=0.1,
        )

        self.assertEqual(policy_loss.ndim, 0)
        self.assertEqual(value_loss.ndim, 0)
        self.assertIn("policy/approx_kl", stats)
        self.assertIn("value/mean", stats)


class MonitoringTests(unittest.TestCase):
    def test_gpu_tracker_with_no_devices_returns_empty_snapshots(self):
        from dpppo.monitoring.gpu import GpuMemoryTracker

        tracker = GpuMemoryTracker(devices=[])
        self.assertEqual(tracker.snapshot(), {})
        self.assertEqual(tracker.peak_snapshot(), {})

    def test_jsonl_logger_writes_runtime_events(self):
        from dpppo.monitoring.logger import JsonlMetricsLogger

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "runtime_stats.jsonl")
            logger = JsonlMetricsLogger(path)
            logger.log({"stage": "sft", "step": 1, "gpu": {"cuda:0": {"allocated_mb": 12.5}}})
            logger.close()

            with open(path, "r", encoding="utf-8") as handle:
                row = json.loads(handle.readline())

        self.assertEqual(row["stage"], "sft")
        self.assertEqual(row["step"], 1)
        self.assertEqual(row["gpu"]["cuda:0"]["allocated_mb"], 12.5)

    def test_stage_timer_uses_injected_clock(self):
        from dpppo.monitoring.runtime import StageTimer

        ticks = iter([10.0, 13.5])
        timer = StageTimer(clock=lambda: next(ticks))
        timer.start("ppo")
        summary = timer.stop()

        self.assertEqual(summary["stage"], "ppo")
        self.assertTrue(math.isclose(summary["duration_seconds"], 3.5))

    def test_null_monitor_does_not_create_metrics_files(self):
        from dpppo.monitoring.callbacks import NullRunMonitor

        with tempfile.TemporaryDirectory() as tmpdir:
            monitor = NullRunMonitor()
            monitor.start_stage("sft")
            monitor.log_step("sft", 1, metrics={"loss": 1.0})
            monitor.stop_stage()
            monitor.close()

            self.assertFalse(os.path.exists(os.path.join(tmpdir, "metrics")))


class ConfigTests(unittest.TestCase):
    def test_config_loader_reads_nested_yaml(self):
        from dpppo.config import load_experiment_config

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "config.yaml")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(
                    "\n".join(
                        [
                            "experiment_name: smoke",
                            "model:",
                            "  name: sshleifer/tiny-gpt2",
                            "privacy:",
                            "  enabled: true",
                            "  target_epsilon: 4.0",
                            "training:",
                            "  seed: 123",
                        ]
                    )
                )

            config = load_experiment_config(path)

        self.assertEqual(config.experiment_name, "smoke")
        self.assertEqual(config.model.name, "sshleifer/tiny-gpt2")
        self.assertTrue(config.privacy.enabled)
        self.assertEqual(config.privacy.target_epsilon, 4.0)
        self.assertEqual(config.training.seed, 123)

    def test_huggingface_loader_kwargs_respect_offline_env(self):
        from dpppo.models.loading import _from_pretrained_kwargs

        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}, clear=False):
            kwargs = _from_pretrained_kwargs(cache_dir="/tmp/cache")

        self.assertEqual(kwargs["cache_dir"], "/tmp/cache")
        self.assertTrue(kwargs["local_files_only"])


if __name__ == "__main__":
    unittest.main()
