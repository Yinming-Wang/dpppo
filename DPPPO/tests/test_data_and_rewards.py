import os
import random
import sys
import unittest


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class SimpleTokenizer:
    bos_token = "<bos>"
    eos_token = "<eos>"
    pad_token = "<pad>"
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, text, truncation=False, max_length=None):
        tokens = [len(part) for part in text.split()]
        if truncation and max_length is not None:
            return tokens[:max_length]
        return tokens

    def decode(self, ids, skip_special_tokens=True):
        del skip_special_tokens
        return " ".join(f"tok{item}" for item in ids)


class ImdbDataTests(unittest.TestCase):
    def test_canonicalize_imdb_dataset_name_accepts_legacy_short_name(self):
        from dpppo.data.imdb import canonicalize_imdb_dataset_name

        self.assertEqual(canonicalize_imdb_dataset_name("imdb"), "stanfordnlp/imdb")
        self.assertEqual(canonicalize_imdb_dataset_name("stanfordnlp/imdb"), "stanfordnlp/imdb")

    def test_make_imdb_ppo_sample_uses_random_prefix_length(self):
        from dpppo.data.imdb import make_imdb_ppo_sample

        sample = make_imdb_ppo_sample(
            {"text": "alpha beta gamma delta"},
            tokenizer=SimpleTokenizer(),
            rng=random.Random(3),
            min_prompt_tokens=2,
            max_prompt_tokens=2,
        )

        self.assertEqual(sample["input_ids"], [5, 4])
        self.assertEqual(sample["query"], "tok5 tok4")
        self.assertEqual(sample["review"], "alpha beta gamma delta")


class SummarizationDataTests(unittest.TestCase):
    def test_format_preference_pair_places_chosen_summary_first(self):
        from dpppo.data.summarization import format_preference_pair

        sample = {
            "info": {"post": "original post", "article": None},
            "summaries": [{"text": "bad"}, {"text": "good"}],
            "choice": 1,
        }
        result = format_preference_pair(sample, separator="\nTL;DR: ")

        self.assertEqual(result["chosen_text"], "original post\nTL;DR: good")
        self.assertEqual(result["rejected_text"], "original post\nTL;DR: bad")


class SentimentRewardTests(unittest.TestCase):
    def test_extract_positive_score_accepts_twitter_roberta_labels(self):
        from dpppo.rewards.sentiment import extract_positive_score

        scores = [
            {"label": "LABEL_0", "score": -1.0},
            {"label": "LABEL_1", "score": 0.2},
            {"label": "LABEL_2", "score": 3.5},
        ]

        self.assertEqual(extract_positive_score(scores), 3.5)

    def test_extract_positive_score_accepts_named_positive_label(self):
        from dpppo.rewards.sentiment import extract_positive_score

        scores = [{"label": "negative", "score": 0.1}, {"label": "positive", "score": 0.9}]

        self.assertEqual(extract_positive_score(scores), 0.9)


if __name__ == "__main__":
    unittest.main()
