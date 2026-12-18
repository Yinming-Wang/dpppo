#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
source scripts/reddit_runtime.sh

DRY_RUN="${DRY_RUN:-0}"
for option in "$@"; do
  if [[ "$option" == --dry-run ]]; then DRY_RUN=1; else echo "Unknown option: $option" >&2; exit 2; fi
done
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-checkpoints}"
configure_reddit_model
if [[ "$MODEL_SIZE" == gpt2-large ]]; then
  CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-100 200 300 400 500}"
else
  CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-500 1000 1500 2000}"
fi
read -r -a checkpoint_steps <<< "$CHECKPOINT_STEPS"
for step in "${checkpoint_steps[@]}"; do
  [[ "$step" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid checkpoint step.' >&2; exit 2; }
done
OUT_ROOT="${OUT_ROOT:-results/${MODEL_TAG}_unique_eval_$(date '+%Y%m%d-%H%M%S')-$$}"
EVAL_SAMPLES="${EVAL_SAMPLES:-200}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
EVAL_SPLIT="${EVAL_SPLIT:-validation}"
EVAL_SEED="${EVAL_SEED:-42}"
SAMPLE_SELECTION="${SAMPLE_SELECTION:-unique_random}"
if [[ "$EVAL_SAMPLES" != -1 && ! "$EVAL_SAMPLES" =~ ^[1-9][0-9]*$ ]] ||
   [[ ! "$EVAL_BATCH_SIZE" =~ ^[1-9][0-9]*$ || ! "$MAX_NEW_TOKENS" =~ ^[1-9][0-9]*$ ]] ||
   (( MAX_NEW_TOKENS > 1023 )) || [[ "$EVAL_SPLIT" != validation && "$EVAL_SPLIT" != test ]]; then
  echo 'Invalid evaluation sample count, batch size, generation limit, or split.' >&2; exit 2
fi
if [[ "$SAMPLE_SELECTION" != unique_random && "$SAMPLE_SELECTION" != first ]]; then
  echo 'SAMPLE_SELECTION must be unique_random or first.' >&2; exit 2
fi
initialize_reddit_runtime
if [[ "$DRY_RUN" != 1 ]]; then
  "$PYTHON_BIN" scripts/check_eval_environment.py
  require_adapter_checkpoint "$REWARD_MODEL_PATH" && [[ -f "$REWARD_MODEL_PATH/reward_model.pt" ]] || {
    echo "Missing reward checkpoint: $REWARD_MODEL_PATH" >&2; exit 1;
  }
  require_matching_base_model "$REWARD_MODEL_PATH"
fi
require_empty_destination "$OUT_ROOT"
echo "Evaluating $((5 * ${#checkpoint_steps[@]})) checkpoints: selection=$SAMPLE_SELECTION; samples=$EVAL_SAMPLES; split=$EVAL_SPLIT; seed=$EVAL_SEED."
echo "Model: $MODEL_SIZE | Reward: $REWARD_MODEL_PATH"
echo "Results: $OUT_ROOT"
summary_args=(scripts/summarize_evaluations.py --out_root "$OUT_ROOT" --checkpoint_root "$CHECKPOINT_ROOT"
  --model_size "$MODEL_SIZE" --model_prefix "$MODEL_PREFIX" --split "$EVAL_SPLIT" --seed "$EVAL_SEED"
  --checkpoint_steps "${checkpoint_steps[@]}")
for epsilon in 1 2 4 8 inf; do
  for step in "${checkpoint_steps[@]}"; do
    model_path="$CHECKPOINT_ROOT/${MODEL_PREFIX}_eps$epsilon/checkpoint-step-$step"
    run_prefix="$OUT_ROOT/epsilon_$epsilon/step_$step/eval_results"
    args=(-u scripts/evaluation.py --model_path "$model_path" --reward_model_path "$REWARD_MODEL_PATH"
      --dataset_config comparisons --split "$EVAL_SPLIT" --num_samples "$EVAL_SAMPLES"
      --sample_selection "$SAMPLE_SELECTION"
      --batch_size "$EVAL_BATCH_SIZE" --max_new_tokens "$MAX_NEW_TOKENS" --seed "$EVAL_SEED"
      --print_every 10 --show_examples 0 --out_jsonl "$run_prefix.jsonl")
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] epsilon=$epsilon step=$step"
    if [[ "$DRY_RUN" == 1 ]]; then
      printf '%q ' "$PYTHON_BIN" "${args[@]}"; printf '\n'; continue
    fi
    mkdir -p "$(dirname "$run_prefix")"
    if ! require_adapter_checkpoint "$model_path"; then
      echo "Missing or incomplete checkpoint: $model_path" | tee "$run_prefix.log"
      printf '%s\n' missing_checkpoint > "$run_prefix.status"
    elif ! require_matching_base_model "$model_path" > "$run_prefix.log" 2>&1; then
      cat "$run_prefix.log"
      printf '%s\n' model_mismatch > "$run_prefix.status"
    else
      printf '%s\n' running > "$run_prefix.status"
      if "$PYTHON_BIN" "${args[@]}" 2>&1 | tee "$run_prefix.log"; then
        printf '%s\n' ok > "$run_prefix.status"
      else
        printf '%s\n' eval_failed > "$run_prefix.status"
        echo "Evaluation failed; continuing. See $run_prefix.log" >&2
      fi
    fi
    "$PYTHON_BIN" "${summary_args[@]}" --allow-incomplete --quiet
  done
done
if [[ "$DRY_RUN" == 1 ]]; then
  echo 'Dry run complete; no evaluation started.'
else
  "$PYTHON_BIN" "${summary_args[@]}"
fi
