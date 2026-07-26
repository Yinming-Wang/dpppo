from __future__ import annotations

import argparse

from dpppo.evaluation.metrics import rouge_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute ROUGE for generated summaries.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--references", required=True)
    args = parser.parse_args()

    predictions = _read_lines(args.predictions)
    references = _read_lines(args.references)
    print(dict(rouge_summary(predictions, references)))


def _read_lines(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


if __name__ == "__main__":
    main()

