import os
import sys
import unittest

import torch


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 99
    pad_token = "<pad>"
    eos_token = "<eos>"
    padding_side = "right"

    def encode(self, text, add_special_tokens=False, truncation=False, max_length=None):
        del add_special_tokens
        ids = [ord(char) % 50 + 1 for char in text]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return ids

    def decode(self, ids, skip_special_tokens=True):
        del skip_special_tokens
        return " ".join(str(int(item)) for item in ids)


class DataTests(unittest.TestCase):
    def test_split_imdb_texts_is_deterministic_and_disjoint(self):
        from dpppo.data import split_imdb_texts

        texts = [f"review {idx}" for idx in range(10)]
        first = split_imdb_texts(texts, seed=7)
        second = split_imdb_texts(texts, seed=7)

        self.assertEqual(first.d1_texts, second.d1_texts)
        self.assertEqual(first.d3_texts, second.d3_texts)
        self.assertEqual(len(first.d1_texts), 5)
        self.assertEqual(len(first.d3_texts), 5)
        self.assertTrue(set(first.d1_texts).isdisjoint(first.d3_texts))

    def test_make_prompt_keeps_requested_token_prefix(self):
        from dpppo.data import make_prompt

        prompt = make_prompt("abcdef", FakeTokenizer(), max_prompt_tokens=3)

        self.assertEqual(prompt, "48 49 50")

    def test_left_pad_prompts_returns_attention_mask(self):
        from dpppo.data import left_pad_token_ids

        input_ids, attention_mask = left_pad_token_ids([[1, 2, 3], [4]], pad_token_id=0)

        self.assertEqual(input_ids.tolist(), [[1, 2, 3], [0, 0, 4]])
        self.assertEqual(attention_mask.tolist(), [[1, 1, 1], [0, 0, 1]])


class PrivacyTests(unittest.TestCase):
    def test_private_ppo_requires_single_ppo_epoch(self):
        from dpppo.privacy import validate_ppo_epochs

        validate_ppo_epochs(privacy_enabled=True, ppo_epochs=1)
        with self.assertRaises(ValueError):
            validate_ppo_epochs(privacy_enabled=True, ppo_epochs=2)

    def test_compute_optimizer_steps_counts_minibatches(self):
        from dpppo.privacy import compute_optimizer_steps

        self.assertEqual(
            compute_optimizer_steps(dataset_size=8192, batch_size=4096, mini_batch_size=256, ppo_epochs=1),
            32,
        )

    def test_manual_dp_sgd_step_clips_per_sample_gradients(self):
        from dpppo.privacy import manual_dp_sgd_step

        weight = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = torch.optim.SGD([weight], lr=1.0)
        losses = [(weight * 10.0).sum(), (weight * 0.5).sum()]

        stats = manual_dp_sgd_step(
            losses=losses,
            parameters=[weight],
            optimizer=optimizer,
            max_grad_norm=1.0,
            noise_multiplier=0.0,
        )

        self.assertAlmostEqual(weight.item(), 0.25, places=5)
        self.assertEqual(stats["dp/num_examples"], 2)
        self.assertGreater(stats["dp/grad_norm_mean"], 1.0)

    def test_run_dpppo_minibatch_count_handles_partial_batches(self):
        scripts_root = os.path.join(PROJECT_ROOT, "scripts")
        if scripts_root not in sys.path:
            sys.path.insert(0, scripts_root)
        from run_dpppo import minibatch_count

        self.assertEqual(minibatch_count(batch_size=33, mini_batch_size=16, ppo_epochs=1), 3)
        self.assertEqual(minibatch_count(batch_size=32, mini_batch_size=16, ppo_epochs=1), 2)


class PpoMathTests(unittest.TestCase):
    def test_response_mask_marks_only_generated_tokens(self):
        from dpppo.ppo import build_response_mask

        mask = build_response_mask(sequence_length=6, query_length=3, response_length=2)

        self.assertEqual(mask.tolist(), [0, 0, 1, 1, 0])

    def test_kl_rewards_add_score_to_last_response_token(self):
        from dpppo.ppo import compute_kl_rewards

        logprobs = torch.tensor([[0.1, 0.2, 0.3]])
        ref_logprobs = torch.tensor([[0.0, 0.0, 0.0]])
        mask = torch.tensor([[0, 1, 1]])
        scores = torch.tensor([2.0])

        rewards, non_score = compute_kl_rewards(scores, logprobs, ref_logprobs, mask, kl_coef=0.5)

        self.assertTrue(torch.allclose(non_score, torch.tensor([[-0.0, -0.1, -0.15]])))
        self.assertTrue(torch.allclose(rewards, torch.tensor([[-0.0, -0.1, 1.85]])))

    def test_ppo_sample_losses_returns_one_loss_per_sequence(self):
        from dpppo.ppo import ppo_sample_losses

        old_logprobs = torch.zeros(2, 3)
        new_logprobs = torch.tensor([[0.0, 0.1, 0.0], [0.0, -0.2, 0.0]])
        old_values = torch.zeros(2, 3)
        new_values = torch.zeros(2, 3)
        rewards = torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
        mask = torch.tensor([[0, 1, 0], [0, 1, 0]])

        losses, stats = ppo_sample_losses(
            old_logprobs=old_logprobs,
            old_values=old_values,
            rewards=rewards,
            new_logprobs=new_logprobs,
            new_values=new_values,
            mask=mask,
        )

        self.assertEqual(losses.shape, (2,))
        self.assertIn("policy/approx_kl", stats)
        self.assertTrue(torch.isfinite(losses).all())


class RewardTests(unittest.TestCase):
    def test_extract_positive_score_accepts_label_variants(self):
        from dpppo.rewards import extract_positive_score

        score = extract_positive_score(
            [
                {"label": "LABEL_0", "score": 0.1},
                {"label": "LABEL_2", "score": 0.9},
            ],
            positive_label="LABEL_2",
        )

        self.assertEqual(score, 0.9)


class ModelingTests(unittest.TestCase):
    def test_trainable_selection_keeps_full_model_trainable_without_lora(self):
        from dpppo.modeling import set_trainable_lora_and_value_head

        class TinyPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base_model = torch.nn.Linear(1, 1)
                self.value_head = torch.nn.Linear(1, 1)

        model = TinyPolicy()
        set_trainable_lora_and_value_head(model)

        self.assertTrue(model.base_model.weight.requires_grad)
        self.assertTrue(model.value_head.weight.requires_grad)

    def test_trainable_selection_freezes_base_when_lora_exists(self):
        from dpppo.modeling import set_trainable_lora_and_value_head

        class TinyPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base_model = torch.nn.Linear(1, 1)
                self.base_model.lora_A = torch.nn.Linear(1, 1)
                self.value_head = torch.nn.Linear(1, 1)

        model = TinyPolicy()
        set_trainable_lora_and_value_head(model)

        self.assertFalse(model.base_model.weight.requires_grad)
        self.assertTrue(model.base_model.lora_A.weight.requires_grad)
        self.assertTrue(model.value_head.weight.requires_grad)

    def test_value_head_uses_base_model_dtype(self):
        from dpppo.modeling import CausalLMWithValueHead

        class TinyBase(torch.nn.Module):
            config = type("Config", (), {"hidden_size": 2})()

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float16))

            def forward(self, input_ids=None, attention_mask=None, output_hidden_states=None, return_dict=None):
                del attention_mask, output_hidden_states, return_dict
                batch, length = input_ids.shape
                hidden = torch.ones(batch, length, 2, dtype=self.weight.dtype)
                logits = torch.ones(batch, length, 4, dtype=self.weight.dtype)
                return type("Output", (), {"hidden_states": (hidden,), "logits": logits})()

        model = CausalLMWithValueHead(TinyBase())

        self.assertEqual(model.value_head.weight.dtype, torch.float16)


if __name__ == "__main__":
    unittest.main()
