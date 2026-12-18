from __future__ import annotations

import pathlib
import sys
import types
import unittest

import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reward.modeling_reward import RewardModel  # noqa: E402


class _FakeBackbone(torch.nn.Module):
    def __init__(self, vocab_size: int = 8, hidden_size: int = 4) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab_size, hidden_size)
        with torch.no_grad():
            self.emb.weight.copy_(
                torch.arange(vocab_size * hidden_size, dtype=torch.float32).view(vocab_size, hidden_size) / 10.0
            )
        self.config = types.SimpleNamespace(hidden_size=hidden_size)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.emb

    def forward(self, input_ids, attention_mask=None, output_hidden_states=True, return_dict=True):
        hidden = self.emb(input_ids)
        return types.SimpleNamespace(hidden_states=(hidden,))


class RewardModelPaddingTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = RewardModel(_FakeBackbone(), hidden_size=4)
        self.model.eval()

    def test_left_and_right_padding_yield_identical_rewards(self) -> None:
        right_ids = torch.tensor([[1, 2, 3, 4, 5], [1, 2, 0, 0, 0]])
        right_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]])

        left_ids = torch.tensor([[1, 2, 3, 4, 5], [0, 0, 0, 1, 2]])
        left_mask = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 0, 1, 1]])

        with torch.no_grad():
            right_rewards = self.model(right_ids, right_mask)
            left_rewards = self.model(left_ids, left_mask)

        self.assertTrue(torch.allclose(right_rewards, left_rewards))

    def test_matches_unpadded_single_sequence(self) -> None:
        ids = torch.tensor([[1, 2, 0, 0]])
        mask = torch.tensor([[1, 1, 0, 0]])
        single_ids = torch.tensor([[1, 2]])
        single_mask = torch.tensor([[1, 1]])

        with torch.no_grad():
            padded = self.model(ids, mask)
            single = self.model(single_ids, single_mask)

        self.assertTrue(torch.allclose(padded, single, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
