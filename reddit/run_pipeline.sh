#!/bin/bash

# 开启严格模式：任何一步报错退出，脚本立刻终止
set -e

echo "========================================"
echo "🚀 [1/4] 开始执行 SFT (监督微调)..."
echo "========================================"
HF_ENDPOINT=https://hf-mirror.com python scripts/run_sft.py \
  --model_name gpt2-large \
  --dataset_config comparisons \
  --save_dir checkpoints/sftlarge

echo "========================================"
echo "🚀 [2/4] 开始训练 Reward Model (奖励模型)..."
echo "========================================"
python scripts/run_reward.py \
  --model_name gpt2-large \
  --dataset_config comparisons \
  --save_dir checkpoints/rewardlarge

echo "========================================"
echo "🚀 [3/4] 开始执行 GRPO (强化学习)..."
echo "========================================"
# 注意：如果前面的步骤将模型保存在了类似 checkpoint-500 的子文件夹，
# 你可能需要在此处修改路径，例如改为 checkpoints/sftmedium/checkpoint-500
python scripts/run_grpo.py \
  --policy_init checkpoints/sftlarge \
  --ref_model checkpoints/sftlarge \
  --reward_model_dir checkpoints/rewardlarge \
  --save_dir checkpoints/dprankgrpolarge \
  --group_size 4 \
  --relative_reward_clip 1.0 \
  --epsilon 4.0 \
  --max_steps 500

echo "========================================"
echo "🚀 [4/4] 开始执行 Evaluation (模型评估)..."
echo "========================================"
python scripts/evaluation.py \
  --model_path checkpoints/dprankgrpolarge \
  --reward_model_path checkpoints/rewardlarge \
  --split validation \
  --num_samples 200 

echo "========================================"
echo "🎉 所有流程执行完毕！"
echo "========================================"
