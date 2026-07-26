import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import Dataset


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class FakeTokenizer:
    pad_token_id = 0

    def pad(self, features, padding=True, max_length=None, pad_to_multiple_of=None, return_tensors="pt"):
        max_len = max(len(item["input_ids"]) for item in features)
        input_ids = []
        attention_mask = []
        for item in features:
            ids = list(item["input_ids"])
            pad_len = max_len - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad_len)
            attention_mask.append([1] * len(ids) + [0] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


class CollatorTests(unittest.TestCase):
    def test_causal_lm_collator_adds_labels_and_position_ids(self):
        from dpppo.data.collators import CausalLMCollator

        collator = CausalLMCollator(FakeTokenizer())
        batch = collator([{"input_ids": [5, 6, 7]}, {"input_ids": [8]}])

        self.assertEqual(batch["input_ids"].shape, (2, 3))
        self.assertEqual(batch["labels"][0].tolist(), [5, 6, 7])
        self.assertEqual(batch["labels"][1].tolist(), [8, -100, -100])
        self.assertTrue(torch.equal(batch["position_ids"], torch.tensor([[0, 1, 2], [0, 1, 2]])))
        self.assertEqual(batch["attention_mask"][1].tolist(), [1, 0, 0])

    def test_preference_collator_pads_chosen_and_rejected_sequences(self):
        from dpppo.data.collators import PreferenceDataCollator

        collator = PreferenceDataCollator(FakeTokenizer())
        batch = collator(
            [
                {"chosen_input_ids": [1, 2], "rejected_input_ids": [3]},
                {"chosen_input_ids": [4], "rejected_input_ids": [5, 6, 7]},
            ]
        )

        self.assertEqual(batch["chosen_input_ids"].shape, (2, 2))
        self.assertEqual(batch["rejected_input_ids"].shape, (2, 3))
        self.assertIn("chosen_position_ids", batch)
        self.assertIn("rejected_position_ids", batch)


class PrivacyTests(unittest.TestCase):
    def test_sample_rate_accounts_for_gradient_accumulation(self):
        from dpppo.privacy.accounting import compute_sample_rate

        self.assertEqual(compute_sample_rate(batch_size=128, dataset_size=1000, gradient_accumulation_steps=2), 0.256)

    def test_private_ppo_requires_single_ppo_epoch(self):
        from dpppo.privacy.validation import validate_private_ppo

        validate_private_ppo(privacy_enabled=True, ppo_epochs=1)
        with self.assertRaises(ValueError):
            validate_private_ppo(privacy_enabled=True, ppo_epochs=2)

    def test_ppo_optimizer_steps_count_minibatches_not_outer_batches(self):
        from dpppo.privacy.accounting import compute_ppo_optimizer_steps

        self.assertEqual(
            compute_ppo_optimizer_steps(dataset_size=8192, batch_size=4096, mini_batch_size=256, ppo_epochs=1),
            32,
        )

    def test_privacy_tracker_reports_epsilon_after_steps(self):
        from dpppo.privacy.accounting import PrivacyTracker

        tracker = PrivacyTracker(noise_multiplier=1.0, sample_rate=0.01, delta=1e-5, accountant="rdp")
        tracker.step()
        report = tracker.report()

        self.assertEqual(report.steps, 1)
        self.assertIsNotNone(report.epsilon)

    def test_resolve_noise_multiplier_estimates_when_not_configured(self):
        from dpppo.config import ExperimentConfig
        from dpppo.scripts.common import resolve_noise_multiplier

        config = ExperimentConfig()
        config.privacy.enabled = True
        config.privacy.noise_multiplier = None
        config.privacy.target_epsilon = 4.0
        config.privacy.accountant = "rdp"
        config.training.gradient_accumulation_steps = 2

        with patch("dpppo.scripts.common.estimate_noise_multiplier", return_value=1.25) as estimate:
            noise = resolve_noise_multiplier(config, dataset_size=100, steps=5, batch_size=10)

        self.assertEqual(noise, 1.25)
        estimate.assert_called_once_with(
            target_epsilon=4.0,
            target_delta=0.01,
            sample_rate=0.2,
            steps=5,
            accountant="rdp",
        )


class RuntimeMonitorTests(unittest.TestCase):
    def test_run_monitor_writes_step_and_stage_summary(self):
        from dpppo.monitoring.callbacks import RunMonitor

        with tempfile.TemporaryDirectory() as tmpdir:
            monitor = RunMonitor(output_dir=tmpdir, log_gpu_memory=False, clock=iter([1.0, 1.0, 2.0, 4.5]).__next__)
            monitor.start_stage("sft")
            monitor.log_step("sft", step=1, metrics={"loss": 0.25}, samples=8, tokens=32)
            summary = monitor.stop_stage(extra={"epsilon": 3.2})
            monitor.close()

            stats_path = os.path.join(tmpdir, "metrics", "runtime_stats.jsonl")
            summary_path = os.path.join(tmpdir, "metrics", "runtime_summary.json")

            self.assertTrue(os.path.exists(stats_path))
            self.assertTrue(os.path.exists(summary_path))
            self.assertEqual(summary["stage"], "sft")
            self.assertEqual(summary["epsilon"], 3.2)

    def test_run_monitor_honors_custom_metrics_dir(self):
        from dpppo.monitoring.callbacks import RunMonitor

        with tempfile.TemporaryDirectory() as tmpdir:
            monitor = RunMonitor(
                output_dir=tmpdir,
                metrics_dir="custom_metrics",
                log_gpu_memory=False,
                clock=iter([1.0, 1.0, 2.0]).__next__,
            )
            monitor.start_stage("ppo")
            monitor.stop_stage()
            monitor.close()

            self.assertTrue(os.path.exists(os.path.join(tmpdir, "custom_metrics", "runtime_summary.json")))


class TinyDataset(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, index):
        return {"input_ids": torch.tensor([1, 2, 3]), "labels": torch.tensor([1, 2, 3])}


class TinyPreferenceDataset(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, index):
        return {"chosen_input_ids": [3, 3], "rejected_input_ids": [1]}


class TinyCausalModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, input_ids=None, attention_mask=None, labels=None, position_ids=None):
        del attention_mask, position_ids
        loss = (self.weight * input_ids.float()).mean()
        return type("Output", (), {"loss": loss})()


class TinyRewardModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, input_ids=None, attention_mask=None, position_ids=None):
        del position_ids
        masked = input_ids.float() * attention_mask.float()
        logits = self.weight * masked.sum(dim=1, keepdim=True)
        return type("Output", (), {"logits": logits})()


class TrainerTests(unittest.TestCase):
    def test_sft_trainer_runs_one_non_private_step(self):
        from dpppo.trainers.sft import SFTTrainer, SFTTrainerConfig

        model = TinyCausalModel()
        config = SFTTrainerConfig(batch_size=1, learning_rate=0.01, num_epochs=1, max_steps=1)
        trainer = SFTTrainer(model=model, config=config, train_dataset=TinyDataset())
        result = trainer.fit()

        self.assertEqual(result["global_step"], 1)
        self.assertIn("train_loss", result)

    def test_reward_model_trainer_runs_one_non_private_step(self):
        from dpppo.data.collators import PreferenceDataCollator
        from dpppo.trainers.reward_modeling import RewardModelTrainer, RewardModelTrainerConfig

        model = TinyRewardModel()
        config = RewardModelTrainerConfig(batch_size=1, learning_rate=0.01, num_epochs=1, max_steps=1)
        trainer = RewardModelTrainer(
            model=model,
            config=config,
            train_dataset=TinyPreferenceDataset(),
            data_collator=PreferenceDataCollator(FakeTokenizer()),
        )
        result = trainer.fit()

        self.assertEqual(result["global_step"], 1)
        self.assertIn("train_loss", result)

    def test_dpppo_config_enforces_private_single_ppo_epoch(self):
        from dpppo.trainers.dpppo_trainer import DPPPOTrainerConfig

        DPPPOTrainerConfig(batch_size=4, mini_batch_size=2, ppo_epochs=1, privacy_enabled=True)
        with self.assertRaises(ValueError):
            DPPPOTrainerConfig(batch_size=4, mini_batch_size=2, ppo_epochs=2, privacy_enabled=True)

    def test_minibatch_indices_cover_each_batch_position_once(self):
        from dpppo.trainers.dpppo_trainer import minibatch_indices

        batches = minibatch_indices(batch_size=5, mini_batch_size=2, seed=11)
        flattened = sorted(index for batch in batches for index in batch)

        self.assertEqual(flattened, [0, 1, 2, 3, 4])
        self.assertTrue(all(len(batch) <= 2 for batch in batches))


if __name__ == "__main__":
    unittest.main()
