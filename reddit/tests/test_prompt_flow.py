from __future__ import annotations

import pathlib
import sys
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset_utils import build_reward_texts, format_prompt  # noqa: E402


class RedditPromptFlowTests(unittest.TestCase):
    def test_reward_prompt_is_not_wrapped_twice(self) -> None:
        formatted = format_prompt("A short Reddit post.")
        decoded = formatted + " A concise summary."
        reward_texts = build_reward_texts([formatted], [decoded])

        self.assertEqual(reward_texts, [decoded])
        self.assertEqual(reward_texts[0].count("Summarize the following Reddit post."), 1)

    def test_decode_normalization_does_not_prepend_prompt_again(self) -> None:
        formatted = format_prompt("A short Reddit post.")
        decoded_with_normalized_spacing = formatted.replace("\n\n", "\n") + " Summary."
        reward_texts = build_reward_texts([formatted], [decoded_with_normalized_spacing])

        self.assertEqual(reward_texts, [decoded_with_normalized_spacing])
        self.assertEqual(reward_texts[0].count("Summarize the following Reddit post."), 1)


if __name__ == "__main__":
    unittest.main()
