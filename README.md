# DP-PPO (Reddit TL;DR) source-only reproduction

Full source code for the Reddit TL;DR DP-PPO baseline reproduction:

- `dpppo/` — DP-PPO policy-stage trainer/evaluator (`ppo.py`, `train.py`, `privacy.py`, `evaluate.py`, launchers)
- `reddit/` — shared SFT / reward-model / evaluation code, data utilities and ROUGE protocol files

No model weights, datasets, checkpoints or private experiment data are included.
Base models (`gpt2`, `gpt2-medium`, `gpt2-large`) and the dataset
`openai/summarize_from_feedback` (config `comparisons`) are downloaded from
Hugging Face at SFT/reward training time (the launchers default to
`HF_ENDPOINT=https://hf-mirror.com`).

## Environment

```bash
# PyTorch for your GPU first (RTX PRO 6000 Blackwell / RTX 4090 example, CUDA 12.8+)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## 1. Train SFT and reward models (once per model size)

```bash
bash run_sft_reward.sh small    # gpt2
bash run_sft_reward.sh medium   # gpt2-medium
bash run_sft_reward.sh large    # gpt2-large
```

Checkpoints go to the paths expected by `dpppo/scripts/run_dpppo.sh`:
`reddit/checkpoints/sft|reward`, `reddit/checkpoints/gpt2_medium_sft|gpt2_medium_reward`,
`reddit/checkpoints/gpt2_large_pipeline/gpt2_large_sft|gpt2_large_reward`.

You can override the base model with `BASE_MODEL=/path/to/model bash run_sft_reward.sh large`.

## 2. DP-PPO training (2000 updates, checkpoints every 500)

```bash
# sequential
bash train_dpppo_sweep.sh small

# parallel across epsilons (recommended on a 96GB GPU)
PARALLEL=1 bash train_dpppo_sweep.sh small

# single budget
EPSILONS="8" RUN_TAG=myrun bash train_dpppo_sweep.sh small
```

Checkpoints: `dpppo/checkpoints/<size>/eps<epsilon>_sweep_<tag>/` (step 500/1000/1500/final).
Logs: `dpppo/logs/<size>/`.

## 3. Train + evaluate together (5 epsilons in parallel)

```bash
# after SFT/reward checkpoints exist
RUN_TAG=pro6000 bash train_eval_dpppo_parallel.sh small
RUN_TAG=pro6000 bash train_eval_dpppo_parallel.sh medium
RUN_TAG=pro6000 bash train_eval_dpppo_parallel.sh large   # or stage EPSILONS="1 2" / "4 8 inf"
```

For each epsilon this runs training followed immediately by evaluation; the five
epsilon jobs run concurrently by default (`PARALLEL=0` for sequential). Logs:
`dpppo/logs/<size>/eps<eps>_sweep_<tag>.log` and
`dpppo/logs/<size>/eval_eps<eps>_sweep_<tag>.log`. Results:
`dpppo/results/<size>/eps<eps>_sweep_<tag>/step_<step>/`.

## 4. Evaluation only

```bash
cd dpppo
# one budget (evaluates saved checkpoints 500/1000/1500/2000)
TARGET_EPSILON=8 RUN_NAME=<run_name> bash scripts/small/eval.sh
cd ..
```

Results are written under `dpppo/results/small/<run_name>/step_<step>/`.

Evaluation uses the 200-example unique_random validation protocol defined in
`reddit/results/.../eval_results.summary.json` (keep these files).

## Speed notes

The code includes the DP-PPO speed patch: response-position-only LM/value
projection, GPT-2 reward-model fast path, and TF32 matmul on CUDA (set
`DPPPO_DISABLE_TF32=1` for strict FP32).
