from __future__ import annotations

import random
import pathlib
import sys
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from data.dataset_utils import CanonicalSample
from evaluation import select_evaluation_samples


class EvaluationSamplingTests(unittest.TestCase):
    def setUp(self):
        self.posts = [CanonicalSample(f"post {i}", f"reference {i}", "rejected") for i in range(30)]
        self.samples = [self.posts[0]] * 104 + self.posts[1:] + [
            CanonicalSample(" post\n0 ", "another reference", "rejected")
        ]

    def test_unique_random_is_reproducible_diverse_and_does_not_change_global_rng(self):
        state = random.getstate()
        selected = select_evaluation_samples(self.samples, 20, "unique_random", 42)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(len(selected), 20)
        self.assertEqual(len({" ".join(s.prompt.split()) for s in selected}), 20)
        self.assertEqual(selected, select_evaluation_samples(self.samples, 20, "unique_random", 42))
        self.assertNotEqual(selected, select_evaluation_samples(self.samples, 20, "unique_random", 43))

    def test_duplicate_rows_do_not_change_prompt_sampling_or_first_reference(self):
        selected = select_evaluation_samples(self.samples, -1, "unique_random", 42)
        self.assertEqual(len(selected), 30)
        self.assertEqual(selected, select_evaluation_samples(self.posts, -1, "unique_random", 42))
        self.assertEqual(next(s.chosen for s in selected if s.prompt == "post 0"), "reference 0")

    def test_oversized_request_uses_available_unique_posts(self):
        self.assertEqual(len(select_evaluation_samples(self.samples, 200, "unique_random", 42)), 30)

    def test_legacy_first_selection_is_preserved(self):
        self.assertEqual(select_evaluation_samples(self.samples, 20, "first", 42), self.samples[:20])

    def test_invalid_selection_or_count_is_rejected(self):
        for count in (0, -2):
            with self.assertRaises(ValueError):
                select_evaluation_samples(self.samples, count, "unique_random", 42)
        with self.assertRaises(ValueError):
            select_evaluation_samples(self.samples, 20, "unknown", 42)


if __name__ == "__main__":
    unittest.main()
