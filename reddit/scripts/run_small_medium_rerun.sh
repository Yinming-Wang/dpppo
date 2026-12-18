#!/usr/bin/env bash
# Rerun Small (gpt2) and Medium (gpt2-medium) DP-Rank-GRPO + checkpoint evaluation
# with the current fixed trainer (right/left-padding-safe reward scoring, token-level
# k3 KL, ppo_epochs=2).  Existing checkpoints and results are preserved: all new
# outputs go to separate rerun_fixed roots.
#
# Modes:
#   bash scripts/run_small_medium_rerun.sh               # train + evaluate both sizes
#   bash scripts/run_small_medium_rerun.sh --train-only  # train only
#   bash scripts/run_small_medium_rerun.sh --eval-only   # evaluate only
#   bash scripts/run_small_medium_rerun.sh --dry-run     # print commands only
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

initialize_reddit_runtime
export PYTHON_BIN

# Original Small/Medium schedule: 2000 optimizer updates, save every 500.
# run_grpo.py defaults to --ppo_epochs 2 (k3 token-level KL is always on).
export MAX_STEPS=2000
export SAVE_EVERY_STEPS=500
export CHECKPOINT_STEPS="500 1000 1500 2000"
export EVAL_SAMPLES=200

RERUN_ROOT="${RERUN_ROOT:-checkpoints/rerun_fixed}"
RERUN_LOG_ROOT="${RERUN_LOG_ROOT:-logs/rerun_fixed}"
RERUN_RESULT_ROOT="${RERUN_RESULT_ROOT:-results/rerun_fixed}"
RUN_STAMP="$(date '+%Y%m%d-%H%M%S')-$$"

run_size() {
  local size="$1" tag="$2" sft_dir="$3" reward_dir="$4" prefix="$5"
  export MODEL_SIZE="$size"
  export SFT_DIR="$sft_dir"
  export REWARD_MODEL_PATH="$reward_dir"
  export MODEL_PREFIX="$prefix"
  export SAVE_ROOT="$RERUN_ROOT/$tag"
  export CHECKPOINT_ROOT="$SAVE_ROOT"
  export LOG_ROOT="$RERUN_LOG_ROOT/$tag"
  export OUT_ROOT="$RERUN_RESULT_ROOT/${tag}_unique_eval_${RUN_STAMP}"

  echo "===================================================================="
  echo "Size: $size | SFT: $SFT_DIR | Reward: $REWARD_MODEL_PATH"
  echo "Checkpoints: $SAVE_ROOT | Logs: $LOG_ROOT | Evaluation: $OUT_ROOT"
  echo "Schedule: MAX_STEPS=$MAX_STEPS SAVE_EVERY_STEPS=$SAVE_EVERY_STEPS CHECKPOINT_STEPS=$CHECKPOINT_STEPS"
  echo "===================================================================="

  if [[ "$mode" != eval ]]; then
    bash scripts/run_grpo_epsilons.sh "${forward_args[@]}"
  fi
  if [[ "$mode" != train ]]; then
    bash scripts/eval_grpo_checkpoints.sh "${forward_args[@]}"
  fi
}

# Small: reuse checkpoints/sft and checkpoints/reward (unaffected by the GRPO fixes).
run_size gpt2 small checkpoints/sft checkpoints/reward gpt2_dprankgrpo
# Medium: reuse checkpoints/gpt2_medium_sft and checkpoints/gpt2_medium_reward.
run_size gpt2-medium medium checkpoints/gpt2_medium_sft checkpoints/gpt2_medium_reward gpt2_medium_dprankgrpo

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo 'Small/Medium rerun dry run complete; no training or evaluation started.'
else
  echo 'Small/Medium rerun completed.'
fi
