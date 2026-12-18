#!/usr/bin/env bash
# Train DP-PPO and evaluate checkpoints for epsilons 1,2,4,8,inf in parallel.
# Prerequisites: SFT and reward checkpoints already exist for the chosen size
# (run `bash run_sft_reward.sh <size>` first if needed).
#
# Usage:
#   bash train_eval_dpppo_parallel.sh [small|medium|large]
#   PARALLEL=0 bash train_eval_dpppo_parallel.sh small      # sequential fallback
#   EPSILONS="8" RUN_TAG=myrun bash train_eval_dpppo_parallel.sh small
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
size="${1:-small}"
case "$size" in small|medium|large) ;; *) echo 'Choose small, medium, or large.' >&2; exit 2 ;; esac
shift "$(( $# > 0 ? 1 : 0 ))"
if [[ $# != 0 ]]; then echo 'Only the model size argument is supported.' >&2; exit 2; fi

export PYTHON_BIN="${PYTHON_BIN:-python}"
export DEVICE="${DEVICE:-cuda}"
export STEPS="${STEPS:-2000}"
export SAVE_EVERY="${SAVE_EVERY:-500}"
tag="${RUN_TAG:-$(date '+%Y%m%d_%H%M%S')}"
read -r -a budgets <<< "${EPSILONS:-1 2 4 8 inf}"
for epsilon in "${budgets[@]}"; do
  case "$epsilon" in 1|2|4|8|inf) ;; *) echo 'EPSILONS supports 1 2 4 8 inf.' >&2; exit 2 ;; esac
done
for epsilon in "${budgets[@]}"; do
  [[ ! -e "$repo_root/dpppo/checkpoints/$size/eps${epsilon}_sweep_$tag" ]] || {
    echo "Output exists; choose a new RUN_TAG: eps${epsilon}_sweep_$tag" >&2; exit 1;
  }
  [[ ! -e "$repo_root/dpppo/results/$size/eps${epsilon}_sweep_$tag" ]] || {
    echo "Evaluation output exists; choose a new RUN_TAG: eps${epsilon}_sweep_$tag" >&2; exit 1;
  }
done

log_root="$repo_root/dpppo/logs/$size"
mkdir -p "$log_root"

run_one() {
  local epsilon="$1"
  export TARGET_EPSILON="$epsilon" RUN_NAME="eps${epsilon}_sweep_$tag"
  echo "[$(date '+%F %T')] $size epsilon=$epsilon: training..."
  bash "$repo_root/dpppo/scripts/$size/train.sh" \
    > "$log_root/eps${epsilon}_sweep_${tag}.log" 2>&1
  echo "[$(date '+%F %T')] $size epsilon=$epsilon: evaluating..."
  bash "$repo_root/dpppo/scripts/$size/eval.sh" \
    > "$log_root/eval_eps${epsilon}_sweep_${tag}.log" 2>&1
  echo "[$(date '+%F %T')] $size epsilon=$epsilon: done"
}

if [[ "${PARALLEL:-1}" == 1 ]]; then
  pids=()
  for epsilon in "${budgets[@]}"; do
    run_one "$epsilon" &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  exit "$status"
else
  for epsilon in "${budgets[@]}"; do run_one "$epsilon"; done
fi
