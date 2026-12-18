from __future__ import annotations

import contextlib
import io
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import Mock

import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from grpo.trainer import GRPOConfig, GRPOTrainer


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.0))

    def save_pretrained(self, directory):
        torch.save(self.state_dict(), pathlib.Path(directory) / "weights.pt")


class CheckpointTests(unittest.TestCase):
    def run_training(self, directory, *, interval, accumulation=1):
        policy = TinyPolicy()
        reward = torch.nn.Module()
        reward.backbone = TinyPolicy()
        tokenizer = Mock()
        tokenizer.save_pretrained.side_effect = lambda path: (
            pathlib.Path(path) / "tokenizer_config.json"
        ).write_text("{}", encoding="utf-8")
        trainer = GRPOTrainer(
            policy, TinyPolicy(), reward, tokenizer,
            torch.optim.SGD(policy.parameters(), lr=0.01), torch.device("cpu"),
            GRPOConfig(max_steps=4, save_every_steps=interval,
                       grad_accum_steps=accumulation, dp_rank_enabled=False),
        )
        trainer._sample_group = lambda prompts: {
            "full_input_ids": torch.ones(4, 2, dtype=torch.long),
            "full_attention_mask": torch.ones(4, 2, dtype=torch.long),
            "response_starts": torch.zeros(4, dtype=torch.long),
            "expanded_prompts": prompts * 4, "decoded": ["response"] * 4,
            "batch_size": 1,
        }
        trainer._score_rewards = lambda *_: torch.arange(1, 5, dtype=torch.float32)
        trainer._compute_sequence_logprob = lambda model, *_: (
            model.weight * torch.arange(1, 5, dtype=torch.float32)
        )
        with contextlib.redirect_stdout(io.StringIO()):
            trainer.train([{"prompts": ["prompt"]}] * 12, save_dir=directory)
        return policy

    def test_saves_after_optimizer_updates_including_last_step(self):
        for accumulation in (1, 2):
            with self.subTest(accumulation=accumulation), tempfile.TemporaryDirectory() as directory:
                policy = self.run_training(directory, interval=2, accumulation=accumulation)
                root = pathlib.Path(directory)
                self.assertEqual(sorted(p.name for p in root.iterdir()),
                                 ["checkpoint-step-2", "checkpoint-step-4"])
                for step in (2, 4):
                    self.assertTrue((root / f"checkpoint-step-{step}" / "tokenizer_config.json").is_file())
                at_two = torch.load(root / "checkpoint-step-2/weights.pt", weights_only=True)["weight"]
                at_four = torch.load(root / "checkpoint-step-4/weights.pt", weights_only=True)["weight"]
                self.assertNotEqual(at_two.item(), 0.0)
                self.assertNotEqual(at_two.item(), at_four.item())
                self.assertEqual(at_four.item(), policy.weight.item())

    def test_zero_interval_disables_intermediate_saves(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_training(directory, interval=0)
            self.assertEqual(list(pathlib.Path(directory).iterdir()), [])

    def test_negative_interval_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "save_every_steps"):
            GRPOConfig(save_every_steps=-1)


if __name__ == "__main__":
    unittest.main()
