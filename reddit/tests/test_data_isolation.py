from __future__ import annotations

import pathlib
import sys
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset_utils import (  # noqa: E402
    CanonicalSample,
    _select_dataset_split,
    strict_three_way_split,
)


class RedditDataIsolationTests(unittest.TestCase):
    def test_missing_named_split_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Available splits"):
            _select_dataset_split({"train": [1, 2]}, "validation")

    def test_training_partitions_are_pairwise_disjoint(self) -> None:
        samples = [
            CanonicalSample(prompt=f"prompt-{i}", chosen=f"chosen-{i}", rejected=f"rejected-{i}")
            for i in range(40)
        ]
        d1, d2, d3 = strict_three_way_split(samples, seed=42)

        d1_prompts = {sample.prompt for sample in d1}
        d2_prompts = {sample.prompt for sample in d2}
        d3_prompts = {sample.prompt for sample in d3}
        self.assertTrue(d1_prompts.isdisjoint(d2_prompts))
        self.assertTrue(d1_prompts.isdisjoint(d3_prompts))
        self.assertTrue(d2_prompts.isdisjoint(d3_prompts))

    def test_evaluator_loads_a_named_held_out_split_directly(self) -> None:
        source = (PROJECT_ROOT / "scripts" / "evaluation.py").read_text(encoding="utf-8")
        self.assertNotIn("def split_canonical_samples", source)
        self.assertIn("split=args.split", source)
        self.assertNotIn('split="train"', source)

    def test_evaluator_never_scores_with_random_reward_weights(self) -> None:
        source = (PROJECT_ROOT / "scripts" / "evaluation.py").read_text(encoding="utf-8")
        self.assertNotIn("Scores will be random", source)
        self.assertIn("raise FileNotFoundError", source)


if __name__ == "__main__":
    unittest.main()
