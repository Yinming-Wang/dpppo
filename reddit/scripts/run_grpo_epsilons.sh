#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
source scripts/reddit_runtime.sh

DRY_RUN="${DRY_RUN:-0}"
for option in "$@"; do
  if [[ "$option" == --dry-run ]]; then DRY_RUN=1; else echo "Unknown option: $option" >&2; exit 2; fi
done
SAVE_ROOT="${SAVE_ROOT:-checkpoints}"
configure_reddit_model
LOG_ROOT="${LOG_ROOT:-logs/${MODEL_TAG}_pipeline}"
if [[ "$MODEL_SIZE" == gpt2-large ]]; then
  MAX_STEPS="${MAX_STEPS:-500}"
  SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-100}"
else
  MAX_STEPS="${MAX_STEPS:-2000}"
  SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-500}"
fi
if [[ ! "$MAX_STEPS" =~ ^[1-9][0-9]*$ || ! "$SAVE_EVERY_STEPS" =~ ^[1-9][0-9]*$ ]] ||
   (( MAX_STEPS % SAVE_EVERY_STEPS != 0 )); then
  echo 'MAX_STEPS and SAVE_EVERY_STEPS must be positive; MAX_STEPS must be a multiple of SAVE_EVERY_STEPS.' >&2
  exit 2
fi
initialize_reddit_runtime
# Check all destinations before starting any long stage.
needs_sft=1
needs_reward=1
if require_adapter_checkpoint "$SFT_DIR"; then
  require_matching_base_model "$SFT_DIR"
  needs_sft=0
else
  require_empty_destination "$SFT_DIR"
fi
if require_adapter_checkpoint "$REWARD_MODEL_PATH" && [[ -f "$REWARD_MODEL_PATH/reward_model.pt" ]]; then
  require_matching_base_model "$REWARD_MODEL_PATH"
  needs_reward=0
else
  require_empty_destination "$REWARD_MODEL_PATH"
fi
for epsilon in 1 2 4 8 inf; do
  require_empty_destination "$SAVE_ROOT/${MODEL_PREFIX}_eps$epsilon"
done
if [[ "$DRY_RUN" != 1 ]]; then mkdir -p "$LOG_ROOT"; fi
run_stamp="$(date '+%Y%m%d-%H%M%S')-$$"
run_pretraining_stage() {
  local label="$1" log_path="$2"
  shift 2
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $label | Log: $log_path"
  if [[ "$DRY_RUN" == 1 ]]; then
    printf '%q ' "$PYTHON_BIN" "$@"; printf '\n'
  elif ! "$PYTHON_BIN" "$@" 2>&1 | tee "$log_path"; then
    echo "$label failed; GRPO will not start. See $log_path" >&2; exit 1
  fi
}
echo "Model: $MODEL_SIZE | SFT: $SFT_DIR | Reward: $REWARD_MODEL_PATH"
if [[ "$needs_sft" == 1 ]]; then
  run_pretraining_stage 'SFT' "$LOG_ROOT/sft_${run_stamp}.log" \
    -u scripts/run_sft.py --model_name "$BASE_MODEL" --dataset_config comparisons \
    --seed 42 --batch_size 1 --epochs 1 --lr 2e-5 --max_length 768 --save_dir "$SFT_DIR"
  if [[ "$DRY_RUN" != 1 ]]; then
    require_adapter_checkpoint "$SFT_DIR" || { echo 'SFT output is incomplete.' >&2; exit 1; }
    require_matching_base_model "$SFT_DIR"
  fi
else
  echo "Reusing complete SFT: $SFT_DIR"
fi
if [[ "$needs_reward" == 1 ]]; then
  run_pretraining_stage 'Reward training' "$LOG_ROOT/reward_${run_stamp}.log" \
    -u scripts/run_reward.py --model_name "$BASE_MODEL" --dataset_config comparisons \
    --seed 42 --batch_size 1 --epochs 1 --lr 1e-5 --max_length 768 --save_dir "$REWARD_MODEL_PATH"
  if [[ "$DRY_RUN" != 1 ]]; then
    require_adapter_checkpoint "$REWARD_MODEL_PATH" && [[ -f "$REWARD_MODEL_PATH/reward_model.pt" ]] || {
      echo 'Reward output is incomplete.' >&2; exit 1;
    }
    require_matching_base_model "$REWARD_MODEL_PATH"
  fi
else
  echo "Reusing complete reward model: $REWARD_MODEL_PATH"
fi
echo "Independent SFT starts: epsilon=1,2,4,8,inf; steps=$MAX_STEPS; save every $SAVE_EVERY_STEPS updates."
echo 'epsilon=inf uses rank advantages with zero ranking noise.'
for epsilon in 1 2 4 8 inf; do
  save_dir="$SAVE_ROOT/${MODEL_PREFIX}_eps$epsilon"
  log_path="$LOG_ROOT/epsilon_${epsilon}_${run_stamp}.log"
  args=(-u scripts/run_grpo.py --policy_init "$SFT_DIR" --ref_model "$SFT_DIR"
    --reward_model_dir "$REWARD_MODEL_PATH" --dataset_config comparisons
    --seed 42 --batch_size 1 --group_size 4 --epochs 1 --torch_dtype bfloat16 --lr 1e-5
    --epsilon "$epsilon" --relative_reward_clip 1.0 --max_steps "$MAX_STEPS"
    --save_every_steps "$SAVE_EVERY_STEPS" --save_dir "$save_dir")
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting epsilon=$epsilon"
  echo "Model: $save_dir | Log: $log_path"
  if [[ "$DRY_RUN" == 1 ]]; then
    printf '%q ' "$PYTHON_BIN" "${args[@]}"; printf '\n'
    continue
  fi
  if "$PYTHON_BIN" "${args[@]}" 2>&1 | tee "$log_path"; then
    if [[ ! -f "$save_dir/checkpoint-step-$MAX_STEPS/adapter_config.json" ]]; then
      echo "Missing final checkpoint at step $MAX_STEPS. See $log_path" >&2; exit 1
    fi
    echo "Completed epsilon=$epsilon at step $MAX_STEPS."
  else
    echo "Training failed for epsilon=$epsilon. See $log_path" >&2; exit 1
  fi
done
if [[ "$DRY_RUN" == 1 ]]; then echo 'Dry run complete; no training started.'; else echo 'All five epsilon runs completed.'; fi
