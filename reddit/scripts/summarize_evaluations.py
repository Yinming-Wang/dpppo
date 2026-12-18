"""Aggregate structured Reddit checkpoint metrics for the Bash evaluation launcher."""

import argparse
import csv
import json
import math
from pathlib import Path

EPSILONS = ("1", "2", "4", "8", "inf")
STEPS = (500, 1000, 1500, 2000)


def summarize(out_root, checkpoint_root, split="validation", seed=42,
              model_size="gpt2", model_prefix=None, checkpoint_steps=None):
    model_prefix = model_prefix or model_size.replace("-", "_") + "_dprankgrpo"
    steps = checkpoint_steps if checkpoint_steps is not None else (
        (100, 200, 300, 400, 500) if model_size == "gpt2-large" else STEPS
    )
    if not steps or any(step <= 0 for step in steps) or len(set(steps)) != len(steps):
        raise ValueError("Checkpoint steps must be positive and unique")
    rows = []
    expected_fingerprint = None
    for epsilon in EPSILONS:
        for step in steps:
            directory = out_root / f"epsilon_{epsilon}" / f"step_{step}"
            prefix = directory / "eval_results"
            status_path = prefix.with_suffix(".status")
            status = status_path.read_text(encoding="utf-8").strip() if status_path.exists() else "pending"
            row = dict(model=model_size, epsilon=epsilon, step=step, status=status, samples="", average_reward="",
                       rouge1="", rouge2="", rougeL="", split=split, seed=seed,
                       sample_selection="", unique_prompts="", sample_fingerprint="",
                       model_path=str(checkpoint_root / f"{model_prefix}_eps{epsilon}" / f"checkpoint-step-{step}"),
                       data_jsonl=str(prefix.with_suffix(".jsonl")),
                       summary_json=str(prefix.with_suffix(".summary.json")),
                       log_path=str(prefix.with_suffix(".log")))
            if status == "ok":
                try:
                    metrics = json.loads(prefix.with_suffix(".summary.json").read_text(encoding="utf-8"))
                    samples = int(metrics["samples"])
                    values = {key: float(metrics[key]) for key in ("average_reward", "rouge1", "rouge2", "rougeL")}
                    if samples <= 0 or not all(math.isfinite(value) for value in values.values()):
                        raise ValueError("Invalid metrics")
                    fingerprint = metrics.get("sample_fingerprint", "")
                    if fingerprint:
                        if expected_fingerprint is None:
                            expected_fingerprint = fingerprint
                        elif fingerprint != expected_fingerprint:
                            raise ValueError("Evaluation samples differ across checkpoints")
                    row.update(samples=samples, **values)
                    row.update(sample_selection=metrics.get("sample_selection", "unknown"),
                               unique_prompts=metrics.get("unique_prompts", ""),
                               sample_fingerprint=fingerprint)
                except (OSError, ValueError, TypeError, KeyError):
                    row["status"] = "summary_error"
                    status_path.write_text("summary_error\n", encoding="utf-8")
            rows.append(row)
    out_root.mkdir(parents=True, exist_ok=True)
    with (out_root / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"Model: {model_size}", "epsilon step  status              samples average_reward rouge1     rouge2     rougeL"]
    for row in rows:
        metrics = " ".join(f"{row[key]:.6f}" if row[key] != "" else "-"
                           for key in ("average_reward", "rouge1", "rouge2", "rougeL"))
        lines.append(f"{row['epsilon']:<7} {row['step']:<5} {row['status']:<19} {row['samples']!s:<7} {metrics}")
    report = "\n".join(lines) + "\n"
    (out_root / "summary.txt").write_text(report, encoding="utf-8")
    return rows, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_root", type=Path, required=True)
    parser.add_argument("--checkpoint_root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--model_size", default="gpt2")
    parser.add_argument("--model_prefix", default=None)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint_steps", type=int, nargs="+", default=None)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    rows, report = summarize(args.out_root, args.checkpoint_root, args.split, args.seed,
                             args.model_size, args.model_prefix, args.checkpoint_steps)
    if not args.quiet:
        print(report)
        print(f"CSV: {(args.out_root / 'summary.csv').resolve()}")
    if not args.allow_incomplete and any(row["status"] != "ok" for row in rows):
        raise SystemExit("Some checkpoints are missing or failed; see summary.csv and per-run logs.")


if __name__ == "__main__":
    main()
