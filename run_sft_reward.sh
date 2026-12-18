#!/usr/bin/env bash
# Train SFT and reward-model checkpoints for the Reddit DP-PPO reproduction.
# Usage: bash run_sft_reward.sh [small|medium|large]
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
size="${1:-small}"
case "$size" in
  small)
    model="${BASE_MODEL:-gpt2}"
    sft="$repo_root/reddit/checkpoints/sft"
    reward="$repo_root/reddit/checkpoints/reward"
    ;;
  medium)
    model="${BASE_MODEL:-gpt2-medium}"
    sft="$repo_root/reddit/checkpoints/gpt2_medium_sft"
    reward="$repo_root/reddit/checkpoints/gpt2_medium_reward"
    ;;
  large)
    model="${BASE_MODEL:-gpt2-large}"
    sft="$repo_root/reddit/checkpoints/gpt2_large_pipeline/gpt2_large_sft"
    reward="$repo_root/reddit/checkpoints/gpt2_large_pipeline/gpt2_large_reward"
    ;;
  *) echo "Usage: bash run_sft_reward.sh [small|medium|large]" >&2; exit 2 ;;
esac

ROOT_DIR="$repo_root/reddit"
cd "$ROOT_DIR"
source scripts/reddit_runtime.sh
initialize_reddit_runtime
PY="$PYTHON_BIN"
mkdir -p "$(dirname "$sft")" "$(dirname "$reward")"

if [[ ! -f "$sft/adapter_config.json" ]]; then
  echo "[SFT] model=$model -> $sft"
  "$PY" -u scripts/run_sft.py \
    --model_name "$model" --dataset_config comparisons --seed 42 \
    --batch_size 1 --epochs 1 --lr 2e-5 --max_length 768 \
    --save_dir "$sft"
fi

if [[ ! -f "$reward/adapter_config.json" || ! -f "$reward/reward_model.pt" ]]; then
  echo "[REWARD] model=$model -> $reward"
  "$PY" -u scripts/run_reward.py \
    --model_name "$model" --dataset_config comparisons --seed 42 \
    --batch_size 1 --epochs 1 --lr 1e-5 --max_length 768 \
    --save_dir "$reward"
fi

echo "SFT and reward checkpoints ready for $size."
