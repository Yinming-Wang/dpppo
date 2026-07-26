from __future__ import annotations

import argparse

from dpppo.evaluation.metrics import reward_summary
from dpppo.rewards.sentiment import SentimentReward


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute mean positive sentiment reward for generated text file.")
    parser.add_argument("--generations", required=True, help="Text file with one generation per line.")
    parser.add_argument("--reward-model", default="cardiffnlp/twitter-roberta-base-sentiment")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    with open(args.generations, "r", encoding="utf-8") as handle:
        texts = [line.strip() for line in handle if line.strip()]
    rewards = SentimentReward(
        model_name=args.reward_model,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )(texts)
    print(reward_summary(rewards))


if __name__ == "__main__":
    main()

