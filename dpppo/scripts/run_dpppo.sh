#!/usr/bin/env bash
set -euo pipefail

size="${1:-}"
stage="${2:-}"
case "$stage" in
  train|eval|all) ;;
  *) echo 'Choose train, eval, or all.' >&2; exit 2 ;;
esac
shift 2
dry_run=0
if [[ $# -eq 1 && "$1" == --dry-run ]]; then
  dry_run=1
elif [[ $# -ne 0 ]]; then
  echo 'Only --dry-run is accepted.' >&2
  exit 2
fi

dpppo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT_DIR="$(cd -- "$dpppo_dir/../reddit" && pwd)"
# The Large PEFT checkpoint stores its backbone path relative to reddit/.
cd "$ROOT_DIR"
source scripts/reddit_runtime.sh

reference_summary=results/grpo_unique_eval_20261201-170303-656/epsilon_8/step_2000/eval_results.summary.json
case "$size" in
  small)
    MODEL_SIZE=gpt2
    sft=checkpoints/sft
    reward=checkpoints/reward
    ;;
  medium)
    MODEL_SIZE=gpt2-medium
    sft=checkpoints/gpt2_medium_sft
    reward=checkpoints/gpt2_medium_reward
    reference_summary=results/gpt2_medium_unique_eval_20261203-133821-1155/epsilon_8/step_2000/eval_results.summary.json
    ;;
  large)
    MODEL_SIZE=gpt2-large
    sft=checkpoints/gpt2_large_pipeline/gpt2_large_sft
    reward=checkpoints/gpt2_large_pipeline/gpt2_large_reward
    ;;
  *) echo 'Choose small, medium, or large.' >&2; exit 2 ;;
esac
reference_summary="${REFERENCE_SUMMARY:-$reference_summary}"

target_epsilon="${TARGET_EPSILON:-8}"
steps="${STEPS:-2000}"
save_every="${SAVE_EVERY:-500}"
device="${DEVICE:-cuda}"
run_name="${RUN_NAME:-eps$target_epsilon}"
if [[ ! "$steps" =~ ^[1-9][0-9]*$ || ! "$save_every" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo 'STEPS must be a positive integer and SAVE_EVERY a nonnegative integer.' >&2
  exit 2
fi
if [[ ! "$run_name" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
  echo 'RUN_NAME must start with a letter or number and use only letters, numbers, dots, underscores or hyphens.' >&2
  exit 2
fi
case "$device" in
  auto|cpu|cuda) ;;
  *) echo 'DEVICE must be auto, cpu, or cuda.' >&2; exit 2 ;;
esac

checkpoint_root="$dpppo_dir/checkpoints/$size/$run_name"
result_root="$dpppo_dir/results/$size/$run_name"
initialize_reddit_runtime
if [[ "$device" == cpu ]]; then export CUDA_VISIBLE_DEVICES=-1; fi

check_adapter() {
  if ! require_adapter_checkpoint "$1"; then
    echo "Missing or incomplete adapter: $1" >&2
    return 1
  fi
  require_matching_base_model "$1"
}

run_python() {
  if (( dry_run )); then
    printf '%q ' "$PYTHON_BIN" "$@"
    printf '\n'
  else
    "$PYTHON_BIN" "$@"
  fi
}

if (( ! dry_run )); then
  check_adapter "$reward"
  if [[ ! -f "$reward/reward_model.pt" ]]; then
    echo "Missing reward head: $reward/reward_model.pt" >&2
    exit 1
  fi
fi

prepare_evaluation() {
  if [[ -n "${EVAL_STEPS:-}" ]]; then
    read -r -a eval_steps <<< "$EVAL_STEPS"
  else
    eval_steps=()
    if (( save_every > 0 )); then
      for (( step = save_every; step < steps; step += save_every )); do
        eval_steps+=("$step")
      done
    fi
    eval_steps+=("$steps")
  fi
  if [[ ${#eval_steps[@]} -eq 0 ]]; then
    echo 'EVAL_STEPS must contain one or more steps.' >&2
    exit 2
  fi
  if (( ! dry_run )) && [[ ! -f "$reference_summary" ]]; then
    echo "Missing reference evaluation summary: $reference_summary" >&2
    exit 1
  fi

  checkpoints=()
  outputs=()
  local -A selected_steps=()
  for step in "${eval_steps[@]}"; do
    if [[ ! "$step" =~ ^[1-9][0-9]*$ ]] || (( step > steps )); then
      echo "Invalid evaluation step: $step (expected 1 through $steps)." >&2
      exit 2
    fi
    if [[ -n "${selected_steps[$step]:-}" ]]; then
      echo "Duplicate evaluation step: $step" >&2
      exit 2
    fi
    if [[ "$stage" == all ]] && (( step != steps && (save_every == 0 || step % save_every != 0) )); then
      echo "Step $step is not saved by the configured STEPS=$steps and SAVE_EVERY=$save_every." >&2
      exit 2
    fi
    selected_steps[$step]=1
    checkpoint="$checkpoint_root/checkpoint-step-$step"
    if (( step == steps )); then checkpoint="$checkpoint_root/final"; fi
    output="$result_root/step_$step/eval_results"
    if (( ! dry_run )); then
      for suffix in jsonl summary.json comparison.json; do
        if [[ -e "$output.$suffix" ]]; then
          echo "Evaluation output already exists: $output.$suffix" >&2
          exit 1
        fi
      done
    fi
    checkpoints+=("$checkpoint")
    outputs+=("$output.jsonl")
  done
}

train_model() {
  if (( ! dry_run )); then
    check_adapter "$sft"
    if [[ -e "$checkpoint_root" ]]; then
      echo "Training output already exists: $checkpoint_root. Set a fresh RUN_NAME." >&2
      exit 1
    fi
  fi
  local extra_args=()
  if [[ -n "${ROLLOUT_BATCH_SIZE:-}" ]]; then
    extra_args+=(--rollout-batch-size "$ROLLOUT_BATCH_SIZE")
  fi
  run_python -u -B "$dpppo_dir/train.py" --policy-init "$sft" --reward-model-dir "$reward" \
    --device "$device" --target-epsilon "$target_epsilon" --delta 1e-5 \
    --steps "$steps" --save-every "$save_every" --output-dir "$checkpoint_root" \
    "${extra_args[@]}"
}

evaluate_checkpoints() {
  if (( ! dry_run )); then
    for index in "${!checkpoints[@]}"; do
      checkpoint="${checkpoints[index]}"
      check_adapter "$checkpoint"
      "$PYTHON_BIN" -B -c '
import json
import sys
from pathlib import Path

summary = Path(sys.argv[1])
saved_step = json.loads(summary.read_text(encoding="utf-8")).get("completed_steps")
if saved_step != int(sys.argv[2]):
    raise SystemExit(f"Checkpoint step mismatch in {summary}: saved {saved_step}, requested {sys.argv[2]}")
' "$checkpoint/training_summary.json" "${eval_steps[index]}"
    done
  fi
  for index in "${!checkpoints[@]}"; do
    run_python -u -B "$dpppo_dir/evaluate.py" --model-path "${checkpoints[index]}" \
      --reference-summary "$reference_summary" --reward-model-dir "$reward" \
      --out-jsonl "${outputs[index]}"
  done
}

if [[ "$stage" != train ]]; then prepare_evaluation; fi
if [[ "$stage" != eval ]]; then train_model; fi
if [[ "$stage" != train ]]; then evaluate_checkpoints; fi
