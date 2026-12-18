# Reddit TL;DR DP-Rank-GRPO

This project implements the paper's three-stage Reddit alignment pipeline:

- D1: supervised fine-tuning on `(prompt, chosen)`;
- D2: Bradley-Terry reward-model training on `(prompt, chosen, rejected)`;
- D3: DP-Rank-GRPO on prompt-only samples.

D1, D2, and D3 are deterministic and disjoint. Evaluation loads a separate named dataset split and never reconstructs a test set from D3.

## DP-Rank mechanism

For group size `G`, clipping bound `C`, and per-invocation budget `epsilon`:

```text
delta_u = 2 * C
gumbel_scale = 2 * delta_u * (G - 1) / epsilon
              = 4 * C * (G - 1) / epsilon
```

Only the private full ranking is mapped to symmetric advantages and passed to the policy objective. Private-mode training logs do not expose raw reward aggregates. No total-training epsilon is claimed without a composition accountant.

## Setup

```bash
pip install -r requirements.txt
```

The OpenAI dataset loader requires `datasets<3`, already enforced by `requirements.txt`.

## Training

```bash
python scripts/run_sft.py \
  --model_name gpt2-medium \
  --dataset_config comparisons \
  --save_dir checkpoints/sft

python scripts/run_reward.py \
  --model_name gpt2-medium \
  --dataset_config comparisons \
  --save_dir checkpoints/reward

python scripts/run_grpo.py \
  --policy_init checkpoints/sft \
  --ref_model checkpoints/sft \
  --reward_model_dir checkpoints/reward \
  --dataset_config comparisons \
  --group_size 4 \
  --relative_reward_clip 1.0 \
  --epsilon 4.0 \
  --save_dir checkpoints/dprankgrpo
```

Use `--no-dp-rank-enabled` only for the standard-GRPO baseline. Use `--epsilon inf` for a non-private rank-only ablation.

## Sequential epsilon sweep (Bash)

The Bash launchers now default to GPT-2 Medium. From the `reddit` directory:

```bash
bash scripts/run_grpo_epsilons.sh
```

The training launcher first prepares Medium SFT and reward checkpoints if
they do not already exist. Both stages use `gpt2-medium`, batch size 1,
one epoch, and maximum length 768. Existing complete checkpoints are reused
only after verifying their base model. Incomplete nonempty directories cause
an error instead of silently overwriting partial results.

Then the script runs epsilon `1`, `2`, `4`, `8`, and `inf` sequentially. Each run
starts from `checkpoints/gpt2_medium_sft`, uses that same SFT as its reference
and `checkpoints/gpt2_medium_reward` as its reward model,
and trains for 2000 optimizer updates with batch size 1 and group size 4.
`inf` is the rank-only ablation with zero ranking noise.

Models and tokenizers are saved every 500 steps under
`checkpoints/gpt2_medium_dprankgrpo_eps{epsilon}/checkpoint-step-{step}`
(500, 1000, 1500, 2000). Each epsilon also has a final model at its root.
Logs are saved separately in `logs/gpt2_medium_pipeline`. Small checkpoints
and previous evaluation results are preserved.
These are model checkpoints; optimizer/RNG resume is not implemented.

The launcher automatically locates the `reddit-gpt2` Conda environment,
prints its Python path, and disables user site-packages to avoid importing
incompatible packages from another Python installation. Override the
interpreter with `PYTHON_BIN=E:/anaconda_envs/envs/reddit-gpt2/python.exe`.
It reuses the sibling `imdb/.hf_cache` when available unless `HF_HOME` is
already set. It stops on training failure or nonempty output directories;
empty directories left by a failed startup can be reused. Use
`SAVE_ROOT=checkpoints/new_experiment` for a fresh sweep, or `--dry-run` to
inspect the five commands without training.

```bash
SAVE_ROOT=checkpoints/new_experiment bash scripts/run_grpo_epsilons.sh
MAX_STEPS=2000 SAVE_EVERY_STEPS=500 bash scripts/run_grpo_epsilons.sh
```

The actual model size is selected with `MODEL_SIZE=gpt2-medium` (default),
or `MODEL_SIZE=gpt2` to use the original Small paths (`checkpoints/sft`,
`checkpoints/reward`, and `gpt2_dprankgrpo_eps*`). Inputs can be overridden
with `SFT_DIR` and `REWARD_MODEL_PATH`; output names with `MODEL_PREFIX`.

From the existing Windows PowerShell terminal, invoke the same Bash scripts:

```powershell
$env:MODEL_SIZE = "gpt2-medium"
& "E:\Git\Git\bin\bash.exe" scripts/run_grpo_epsilons.sh
```

## Held-out evaluation

```bash
python scripts/evaluation.py \
  --model_path checkpoints/dprankgrpo \
  --reward_model_path checkpoints/reward \
  --split validation \
  --num_samples 200
```

The requested held-out split must exist; the loader will not silently fall back to `train`.

## Batch checkpoint evaluation (Bash)

After the Medium sweep finishes, evaluate all 20 intermediate checkpoints:

```bash
bash scripts/eval_grpo_checkpoints.sh
```

Defaults: epsilon `1,2,4,8,inf`, steps `500,1000,1500,2000`, the same 200
distinct `validation` posts for every checkpoint, batch size 1, seed 42,
and greedy generation with at most 128 new tokens. Posts are deduplicated
by whitespace-normalized text before uniform random sampling. Each post
keeps the first valid chosen summary as its fixed reference. ROUGE inputs
and prompt length limits are identical for all checkpoints. The local
validation cache contains 86043 comparison records covering 6704 distinct
posts; the previous first-200-record evaluation covered only 17 posts.

Results are placed in a fresh `results/gpt2_medium_unique_eval_<timestamp>`
directory. `summary.csv` and `summary.txt` contain epsilon, training step,
model size, status, sample count, mean reward, ROUGE-1, ROUGE-2, and ROUGE-L. Each
`epsilon_<epsilon>/step_<step>` subdirectory contains a log, status file,
sample generations and references (`eval_results.jsonl`), and full-precision
metrics (`eval_results.summary.json`). JSON and CSV also record selection
mode, distinct-post count, and an ordered sample/reference fingerprint.
The summary flags mismatched sample fingerprints as errors. CSV is updated
after each checkpoint.
Missing or failed checkpoints are marked and skipped; the launcher finishes
with a nonzero exit code if any result is missing or failed.
Every policy checkpoint's base model is checked before evaluation; a
checkpoint from the wrong model size is marked `model_mismatch` without
reporting scores under an incorrect model label.

The launcher automatically uses the same `reddit-gpt2` Conda environment
and cache as training. Use `EVAL_SAMPLES=1000` for a larger evaluation,
`CHECKPOINT_ROOT=checkpoints/new_experiment` for an alternate training
output root, `OUT_ROOT=results/my_evaluation` for a fresh output location,
or `--dry-run` to preview commands without loading models.

```bash
EVAL_SAMPLES=1000 bash scripts/eval_grpo_checkpoints.sh
bash scripts/eval_grpo_checkpoints.sh --dry-run
```

In PowerShell after training finishes:

```powershell
$env:MODEL_SIZE = "gpt2-medium"
& "E:\Git\Git\bin\bash.exe" scripts/eval_grpo_checkpoints.sh
```

The evaluator automatically selects Medium checkpoint names and the Medium
reward model. Keep `MODEL_SIZE` consistent between training and evaluation.
It checks required evaluation packages once before starting the sweep. If
`PYTHON_BIN` was left pointing at `imdb-gpt2`, set it explicitly in PowerShell:

```powershell
$env:PYTHON_BIN = "E:/anaconda_envs/envs/reddit-gpt2/python.exe"
& "E:\Git\Git\bin\bash.exe" scripts/eval_grpo_checkpoints.sh
```

Other evaluation overrides are `EVAL_BATCH_SIZE`, `MAX_NEW_TOKENS`,
`EVAL_SPLIT`, `EVAL_SEED`, `REWARD_MODEL_PATH`, and `SAMPLE_SELECTION`.
`SAMPLE_SELECTION=first` reproduces the legacy first-row selection;
the default `unique_random` samples uniformly over distinct posts.
Configuration is passed
through environment variables, matching the IMDb Bash launchers.
The previous PowerShell launchers remain available for existing commands.

Individual evaluation also supports `--out_jsonl results/eval_results.jsonl`
to save sample outputs and a sibling `.summary.json` file. Its default
`--sample_selection unique_random` matches the Bash sweep; use
`--sample_selection first` only to reproduce the older evaluation.

## GPT-2 Large: complete training and evaluation

Use the dedicated Bash entry point to train Large SFT, train its reward
model, run epsilon `1,2,4,8,inf`, and then evaluate all 25 checkpoints.
Large runs 500 optimizer updates per epsilon, saved every 100 steps;
evaluation uses the same 200 distinct validation posts and seed 42.

From Windows PowerShell:

```powershell
cd "H:\毕业设计\最终源代码\reddit"
$env:PYTHON_BIN = "E:/anaconda_envs/envs/reddit-gpt2/python.exe"
& "E:\Git\Git\bin\bash.exe" scripts/run_gpt2_large_pipeline.sh
```

Run the stages separately or inspect commands first:

```powershell
& "E:\Git\Git\bin\bash.exe" scripts/run_gpt2_large_pipeline.sh --train-only
& "E:\Git\Git\bin\bash.exe" scripts/run_gpt2_large_pipeline.sh --eval-only
& "E:\Git\Git\bin\bash.exe" scripts/run_gpt2_large_pipeline.sh --dry-run
```

The Large entry point sets its own model and checkpoint paths even if
the parent terminal still has Medium configuration. It reuses the local
pretrained model `../imdb/models/gpt2-large` when present. Override that
source using `LARGE_BASE_MODEL`. This is a pretrained backbone; Medium or
Small trained policy/reward weights are never used for Large initialization.

- SFT: `checkpoints/gpt2_large_pipeline/gpt2_large_sft`
- Reward: `checkpoints/gpt2_large_pipeline/gpt2_large_reward`
- GRPO: `checkpoints/gpt2_large_pipeline/gpt2_large_dprankgrpo_eps{epsilon}/checkpoint-step-{step}`
- Logs: `logs/gpt2_large_pipeline`
- Evaluation: `results/gpt2_large_unique_eval_<timestamp>/summary.csv`

Large uses epsilon `1, 2, 4, 8, inf`, with 500 GRPO updates per epsilon and
checkpoints every 100 updates. Evaluation and summaries cover steps
`100, 200, 300, 400, 500` (25 checkpoints). Small/Medium retain their existing
2000-update schedule with checkpoints every 500 updates. This shorter Large
schedule does not change the KL implementation or guarantee recovery from
empty-output degeneration.

Use `LARGE_ROOT`, `LARGE_LOG_ROOT`, or `LARGE_OUT_ROOT` to change these roots.
Complete matching SFT/reward checkpoints are reused; an existing GRPO output
causes the training launcher to stop rather than overwrite it. Use
`--eval-only` to reevaluate a completed training run. Evaluation dependencies
are checked before the first training stage. Existing Small/Medium results
are preserved. Large GPU memory usage has not been validated on the current
8GB laptop GPU; the script tests verify orchestration, not peak VRAM.

## Tests

```bash
python -m unittest discover -s tests -v
```
