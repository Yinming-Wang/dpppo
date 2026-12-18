"""Fail once before a checkpoint sweep if its Python lacks evaluation packages."""

import importlib.util
import sys


def check_dependencies():
    required = ("torch", "transformers", "datasets", "peft", "accelerate", "evaluate", "rouge_score")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(
            f"Missing evaluation dependencies: {', '.join(missing)}. "
            f"Set PYTHON_BIN to the reddit-gpt2 Python executable. Current Python: {sys.executable}"
        )


if __name__ == "__main__":
    print(f"Evaluation Python: {sys.executable}", flush=True)
    try:
        check_dependencies()
    except RuntimeError as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
    print("Evaluation dependencies: OK", flush=True)
