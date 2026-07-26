# DPPPO Reproduction

This directory contains a reproduction scaffold for the ICLR 2024 paper
"Privately Aligning Language Models with Reinforcement Learning".

The code implements the paper's three-stage private alignment framework:

1. DP supervised fine-tuning with LoRA.
2. DP reward-model training for human-preference summarization, using the
   OpenAI summarize-from-feedback preference data as the D2 preference dataset.
3. DP PPO, with `ppo_epochs=1` enforced whenever privacy is enabled.

It also includes the no-human-loop IMDb sentiment alignment setting, where a
public sentiment classifier supplies the reward.

The IMDb configs use the current Hugging Face dataset id `stanfordnlp/imdb`.
The loader still accepts the legacy short name `imdb` and maps it to that id.

## Install

From this directory:

```bash
pip install -e .
```

The current parent repository already contains related `dp-transformers` code.
This package is self-contained under `DPPPO/dpppo` and uses modern Opacus,
Transformers, TRL, PEFT, and Datasets APIs.

## Run IMDb

Private:

```bash
python -m dpppo.scripts.train_imdb --config configs/imdb_dp.yaml
```

Non-private baseline:

```bash
python -m dpppo.scripts.train_imdb --config configs/imdb_nonprivate.yaml
```

If the machine has no network access, set `HF_HUB_OFFLINE=1` or `TRANSFORMERS_OFFLINE=1` before launching, and make sure the required models are already cached locally or point `model.name` / `model.reward_model_name` at a local directory.

## Run Summarization

Private:

```bash
python -m dpppo.scripts.train_summarization --config configs/summarization_dp.yaml
```

Non-private baseline:

```bash
python -m dpppo.scripts.train_summarization --config configs/summarization_nonprivate.yaml
```

## Runtime And GPU Statistics

Every training script writes:

```text
outputs/<experiment_name>/metrics/runtime_stats.jsonl
outputs/<experiment_name>/metrics/runtime_summary.json
```

The JSONL file records per-step loss, throughput, samples/sec, tokens/sec, and
GPU memory. The summary file records per-stage wall-clock time and peak GPU
memory for SFT, reward-model training, PPO, and evaluation stages that are run.
Private PPO also logs its mini-batch DP optimizer step count, epsilon, delta,
sample rate, and noise multiplier.

GPU fields include:

- `allocated_mb`
- `reserved_mb`
- `max_allocated_mb`
- `max_reserved_mb`

When CUDA is unavailable, the same code runs and records empty GPU snapshots.

## Tests

This environment did not have `pytest` installed, so the included tests use the
standard library:

```bash
python -m unittest discover -s tests -v
```

From the repository root, use:

```bash
python -m unittest discover -s DPPPO/tests -v
```

## Notes On Exact Paper Results

The configs encode the main paper choices: LoRA rank 4, disjoint D1/D3 TL;DR
post splits, a separate D2 preference dataset, DP-SGD clipping norm 1.0, PRV
accounting, large private batches, and DPPPO `ppo_epochs=1`. Matching the paper
tables still requires substantial GPU time, model/data downloads from Hugging
Face, and per-model hyperparameter tuning.
