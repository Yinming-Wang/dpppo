import math
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import train

from evaluate import comparable_arguments, verify_same_samples
from ppo import ActorCritic, generalized_advantage, ppo_loss
from privacy import PrivateGradient, calibrate_noise, poisson_indices
from train import example_loss, repository_modules


class PPOTest(unittest.TestCase):
    def test_gae_includes_terminal_reward_and_zero_bootstrap(self):
        advantages, returns = generalized_advantage(
            torch.tensor([0.0, 2.0]), torch.tensor([0.5, 1.0]), gamma=1.0, lam=1.0
        )
        torch.testing.assert_close(advantages, torch.tensor([1.5, 1.0]))
        torch.testing.assert_close(returns, torch.tensor([2.0, 2.0]))

    def test_actor_clips_profitable_ratios_for_both_signs(self):
        logprobs = torch.tensor([math.log(1.5), math.log(0.5)], requires_grad=True)
        values = torch.zeros(2, requires_grad=True)
        loss = ppo_loss(logprobs, values, torch.zeros(2), torch.tensor([1.0, -1.0]),
                        torch.ones(2), clip_range=0.2, value_coefficient=0.5)
        loss.backward()
        self.assertAlmostEqual(loss.item(), 0.3, places=5)
        torch.testing.assert_close(logprobs.grad, torch.zeros(2))
        torch.testing.assert_close(values.grad, torch.full((2,), -0.5))

    def test_tiny_gpt2_rollout_has_actor_and_critic_gradients(self):
        from copy import deepcopy
        from peft import LoraConfig, TaskType, get_peft_model
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

        datasets, _, rewards = repository_modules()
        vocabulary = {'[PAD]': 0, '[UNK]': 1, '[EOS]': 2, 'sample': 3, 'post': 4, 'summary': 5}
        tokenizer_model = Tokenizer(models.WordLevel(vocabulary, unk_token='[UNK]'))
        tokenizer_model.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer_model, pad_token='[PAD]',
                                            eos_token='[EOS]', unk_token='[UNK]')
        config = GPT2Config(vocab_size=len(vocabulary), n_positions=64, n_embd=8, n_head=2, n_layer=1,
                            pad_token_id=0, eos_token_id=2, bos_token_id=2)
        actor = get_peft_model(GPT2LMHeadModel(config), LoraConfig(r=2, lora_alpha=2, target_modules=['c_attn'],
                                                                  task_type=TaskType.CAUSAL_LM, fan_in_fan_out=True))
        policy = ActorCritic(actor, config.n_embd).eval()
        old = deepcopy(policy).requires_grad_(False)
        ref = deepcopy(policy).requires_grad_(False)
        reward = rewards.RewardModel(GPT2LMHeadModel(config), config.n_embd).requires_grad_(False).eval()
        args = SimpleNamespace(max_prompt_tokens=32, max_new_tokens=3, kl_beta=0.02, gamma=1.0,
                               gae_lambda=0.95, clip_range=0.2, value_coefficient=0.5)
        loss = example_loss('sample post', args, torch.device('cpu'), tokenizer, policy, old, ref, reward,
                            datasets.format_prompt)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertIsNotNone(policy.value_head.weight.grad)
        self.assertTrue(any(p.grad is not None for p in policy.language_model.parameters() if p.requires_grad))


class PrivacyTest(unittest.TestCase):
    def test_infinite_budget_is_zero_noise_without_finite_privacy_claim(self):
        noise, accountant = calibrate_noise(math.inf, 1e-5, 0.001, 2000)
        self.assertEqual(noise, 0.0)
        for _ in range(3):
            accountant.step(noise_multiplier=noise, sample_rate=0.001)
        self.assertEqual(accountant.get_epsilon(1e-5), math.inf)
        with self.assertRaises(ValueError):
            calibrate_noise(math.inf, 1e-5, 0.001, 2000, requested_multiplier=1.0)

    def test_cli_accepts_inf_and_rejects_nan_negative_inf_and_finite_zero_noise(self):
        with patch('sys.argv', ['train.py', '--target-epsilon', 'inf', '--output-dir', 'unused']):
            self.assertEqual(train.parse_args().target_epsilon, math.inf)
        with patch('sys.argv', ['train.py', '--target-epsilon', 'inf', '--noise-multiplier', '0', '--output-dir', 'unused']):
            self.assertEqual(train.parse_args().noise_multiplier, 0.0)
        for epsilon, noise in [('nan', '1'), ('-inf', '1'), ('8', '0'), ('inf', '1')]:
            with self.subTest(epsilon=epsilon, noise=noise), patch('sys.argv', [
                'train.py', f'--target-epsilon={epsilon}', '--noise-multiplier', noise, '--output-dir', 'unused',
            ]), self.assertRaises(SystemExit):
                train.parse_args()

    def test_clips_each_examples_joint_gradient_before_aggregation(self):
        x = torch.nn.Parameter(torch.tensor([0.0]))
        y = torch.nn.Parameter(torch.tensor([0.0]))
        optimizer = torch.optim.SGD([x, y], lr=1.0)
        private = PrivateGradient([x, y], max_norm=1.0, noise_multiplier=0.0,
                                  normalizer=2.0, generator=torch.Generator().manual_seed(7))
        private.add_example((3 * x + 4 * y).sum())
        private.add_example((-2 * x).sum())
        private.step(optimizer)
        torch.testing.assert_close(x, torch.tensor([0.2]))
        torch.testing.assert_close(y, torch.tensor([-0.4]))

    def test_empty_batch_still_produces_a_noisy_update(self):
        parameter = torch.nn.Parameter(torch.zeros(16))
        optimizer = torch.optim.SGD([parameter], lr=1.0)
        private = PrivateGradient([parameter], max_norm=1.0, noise_multiplier=1.0,
                                  normalizer=2.0, generator=torch.Generator().manual_seed(7))
        private.step(optimizer)
        self.assertGreater(parameter.detach().abs().sum().item(), 0.0)

    def test_full_sampling_has_no_duplicate_records(self):
        self.assertEqual(list(poisson_indices(8, 1.0)), list(range(8)))

    def test_noise_calibration_accounts_for_all_planned_steps(self):
        noise, accountant = calibrate_noise(8.0, 1e-5, 0.05, 10)
        for _ in range(10):
            accountant.step(noise_multiplier=noise, sample_rate=0.05)
        self.assertLessEqual(accountant.get_epsilon(1e-5), 8.0)
        with self.assertRaisesRegex(ValueError, 'exceeds the planned'):
            calibrate_noise(8.0, 1e-5, 0.05, 10, requested_multiplier=0.1)


class EvaluationTest(unittest.TestCase):
    def test_reference_samples_can_be_scored_with_a_size_matched_reward_model(self):
        baseline = {
            'split': 'validation', 'sample_selection': 'unique_random', 'samples': 200,
            'seed': 42, 'max_new_tokens': 128, 'reward_model_path': 'checkpoints/reward',
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reward = root / 'gpt2_large_reward'
            arguments = comparable_arguments(baseline, root / 'model', root / 'eval.jsonl',
                                             reward_model=reward)
            self.assertEqual(arguments[arguments.index('--reward_model_path') + 1], str(reward.resolve()))
            self.assertEqual(arguments[arguments.index('--num_samples') + 1], '200')

    def test_uses_reference_protocol_and_checks_sample_fingerprint(self):
        baseline = {
            'split': 'validation', 'sample_selection': 'unique_random', 'samples': 200,
            'seed': 42, 'max_new_tokens': 128, 'sample_fingerprint': 'same',
            'reward_model_path': 'checkpoints/reward',
        }
        with TemporaryDirectory() as directory:
            model = Path(directory) / 'model'
            output = Path(directory) / 'eval.jsonl'
            arguments = comparable_arguments(baseline, model, output)
            self.assertEqual(arguments[arguments.index('--seed') + 1], '42')
            self.assertEqual(arguments[arguments.index('--num_samples') + 1], '200')
            self.assertEqual(arguments[arguments.index('--sample_selection') + 1], 'unique_random')
        verify_same_samples(baseline, dict(baseline))
        with self.assertRaisesRegex(ValueError, 'sample_fingerprint'):
            verify_same_samples(baseline, dict(baseline, sample_fingerprint='different'))


class ContinuationTest(unittest.TestCase):
    def test_infinite_budget_checkpoint_is_standard_json_and_can_continue(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)
            checkpoint = output_dir / 'checkpoint-step-1000'
            with patch('sys.argv', ['train.py', '--target-epsilon', 'inf', '--output-dir', str(output_dir)]):
                args = train.parse_args()
            metadata = {key: str(value.resolve()) if isinstance(value, Path) else value
                        for key, value in vars(args).items()}
            metadata.update(target_epsilon='inf', dataset=train.DATASET, dataset_config='comparisons',
                            training_split='train / D3', partition_seed=42,
                            accountant='none (zero-noise baseline)', accounted_noise_multiplier=0.0)
            actor = SimpleNamespace(save_pretrained=lambda path, **kwargs: path.mkdir())
            tokenizer = SimpleNamespace(save_pretrained=lambda path: None)
            train.save_model(checkpoint, SimpleNamespace(language_model=actor), tokenizer,
                             metadata, 1000, math.inf)
            raw = (checkpoint / 'training_summary.json').read_text(encoding='utf-8')
            def reject_constant(value):
                raise ValueError(f'Nonstandard JSON constant: {value}')
            saved = json.loads(raw, parse_constant=reject_constant)
            self.assertEqual(saved['accounted_epsilon'], 'inf')
            args.resume_policy_from = checkpoint
            start, noise, accountant = train.prepare_accounting(args)
            self.assertEqual((start, noise), (1000, 0.0))
            self.assertEqual(accountant.get_epsilon(args.delta), math.inf)

    def test_weight_only_continuation_keeps_original_accounting(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)
            checkpoint = output_dir / 'checkpoint-step-1000'
            checkpoint.mkdir()
            with patch('sys.argv', ['train.py', '--target-epsilon', '8', '--output-dir', str(output_dir)]):
                args = train.parse_args()
            metadata = {key: str(value.resolve()) if isinstance(value, Path) else value
                        for key, value in vars(args).items()}
            metadata.update(dataset=train.DATASET, dataset_config='comparisons',
                            training_split='train / D3', partition_seed=42,
                            accountant='Opacus RDP (Poisson sampling)', completed_steps=1000,
                            accounted_noise_multiplier=0.428009033203125,
                            accounted_epsilon=7.1201277359887225)
            (checkpoint / 'training_summary.json').write_text(json.dumps(metadata), encoding='utf-8')
            args.resume_policy_from = checkpoint
            step, noise, accountant = train.prepare_accounting(args)
            self.assertEqual(step, 1000)
            self.assertEqual(noise, metadata['accounted_noise_multiplier'])
            self.assertAlmostEqual(accountant.get_epsilon(args.delta), metadata['accounted_epsilon'])
            for _ in range(1000):
                accountant.step(noise_multiplier=noise, sample_rate=args.sample_rate)
            self.assertAlmostEqual(accountant.get_epsilon(args.delta), 7.994406454549681)
            args.sample_rate = 0.002
            with self.assertRaisesRegex(ValueError, 'sample_rate'):
                train.prepare_accounting(args)


if __name__ == '__main__':
    unittest.main()
