#!/usr/bin/env bash
# Train DP-PPO for epsilon=1,2,4,8,inf. Supports sequential or parallel runs.
# Usage:
#   bash train_dpppo_sweep.sh small
#   PARALLEL=1 bash train_dpppo_sweep.sh small   # run all EPSILONS concurrently
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
size="${1:-small}"
case "$size" in small|medium|large) ;; *) echo 'Choose small, medium, or large.' >&2; exit 2 ;; esac
shift "$(( $# > 0 ? 1 : 0 ))"
options=()
if [[ $# == 1 && "$1" == --dry-run ]]; then options=(--dry-run)
elif [[ $# != 0 ]]; then echo 'Only --dry-run is supported.' >&2; exit 2; fi

export DEVICE="${DEVICE:-cuda}" STEPS="${STEPS:-2000}" SAVE_EVERY="${SAVE_EVERY:-500}"
tag="${RUN_TAG:-$(date '+%Y%m%d_%H%M%S')}"
read -r -a budgets <<< "${EPSILONS:-1 2 4 8 inf}"
for epsilon in "${budgets[@]}"; do
  case "$epsilon" in 1|2|4|8|inf) ;; *) echo 'EPSILONS supports 1 2 4 8 inf.' >&2; exit 2 ;; esac
done
for epsilon in "${budgets[@]}"; do
  [[ ! -e "$repo_root/dpppo/checkpoints/$size/eps${epsilon}_sweep_$tag" ]] || {
    echo 'Output exists; choose a new RUN_TAG.' >&2; exit 1;
  }
done
mkdir -p "$repo_root/dpppo/logs/$size"

run_one() {
  local epsilon="$1"
  export TARGET_EPSILON="$epsilon" RUN_NAME="eps${epsilon}_sweep_$tag"
  echo "[$(date '+%F %T')] $size epsilon=$epsilon | steps=$STEPS | save_every=$SAVE_EVERY"
  if [[ ${#options[@]} == 1 ]]; then
    bash "$repo_root/dpppo/scripts/$size/train.sh" "${options[@]}"
  else
    bash "$repo_root/dpppo/scripts/$size/train.sh" 2>&1 | tee "$repo_root/dpppo/logs/$size/$RUN_NAME.log"
  fi
}

if [[ "${PARALLEL:-0}" == 1 && ${#options[@]} == 0 ]]; then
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
