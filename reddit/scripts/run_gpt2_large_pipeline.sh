#!/usr/bin/env bash
# GPT-2 Large: SFT -> reward model -> five epsilon runs -> checkpoint evaluation.
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
source scripts/reddit_runtime.sh

mode=all
forward_args=()
for option in "$@"; do
  case "$option" in
    --dry-run) forward_args=(--dry-run); export DRY_RUN=1 ;;
    --train-only)
      [[ "$mode" == all ]] || { echo 'Choose only one of --train-only and --eval-only.' >&2; exit 2; }
      mode=train
      ;;
    --eval-only)
      [[ "$mode" == all ]] || { echo 'Choose only one of --train-only and --eval-only.' >&2; exit 2; }
      mode=eval
      ;;
    *) echo "Unknown option: $option" >&2; exit 2 ;;
  esac
done

# Use Large-specific paths even when a parent terminal still has Medium variables.
export MODEL_SIZE=gpt2-large
export MODEL_PREFIX=gpt2_large_dprankgrpo
export MAX_STEPS=500
export SAVE_EVERY_STEPS=100
export CHECKPOINT_STEPS="100 200 300 400 500"
export SAVE_ROOT="${LARGE_ROOT:-checkpoints/gpt2_large_pipeline}"
export CHECKPOINT_ROOT="$SAVE_ROOT"
export SFT_DIR="$SAVE_ROOT/gpt2_large_sft"
export REWARD_MODEL_PATH="$SAVE_ROOT/gpt2_large_reward"
export LOG_ROOT="${LARGE_LOG_ROOT:-logs/gpt2_large_pipeline}"
export OUT_ROOT="${LARGE_OUT_ROOT:-results/gpt2_large_unique_eval_$(date '+%Y%m%d-%H%M%S')-$$}"
if [[ -n "${LARGE_BASE_MODEL:-}" ]]; then
  export BASE_MODEL="$LARGE_BASE_MODEL"
elif [[ -f ../imdb/models/gpt2-large/config.json && -f ../imdb/models/gpt2-large/model.safetensors ]]; then
  export BASE_MODEL=../imdb/models/gpt2-large
else
  export BASE_MODEL=gpt2-large
fi

initialize_reddit_runtime
export PYTHON_BIN
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  # Check ROUGE dependencies before spending time on any training stage.
  "$PYTHON_BIN" scripts/check_eval_environment.py
fi
if [[ "$mode" != train ]]; then require_empty_destination "$OUT_ROOT"; fi
echo "Large pipeline mode=$mode | Base: $BASE_MODEL"
echo "Checkpoints: $SAVE_ROOT | Logs: $LOG_ROOT | Evaluation: $OUT_ROOT"
if [[ "$mode" != eval ]]; then
  bash scripts/run_grpo_epsilons.sh "${forward_args[@]}"
fi
if [[ "$mode" != train ]]; then
  bash scripts/eval_grpo_checkpoints.sh "${forward_args[@]}"
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo 'Large pipeline dry run complete; no training or evaluation started.'
else
  echo 'Large pipeline completed.'
fi
