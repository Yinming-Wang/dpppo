# IMDb DP-PPO Baseline

This is a compact IMDb-only reproduction scaffold for the DP-PPO baseline from
the ICLR 2024 paper "Privately Aligning Language Models with Reinforcement
Learning".

The project is intentionally small:

```text
DPPPO/
  dpppo/
    data.py       IMDb loading, D1/D3 split, prompt/token collators
    modeling.py   Hugging Face model loading, LoRA, value head
    ppo.py        PPO math and the DP-PPO trainer
    privacy.py    PPO privacy checks, manual DP-SGD, epsilon helpers
    rewards.py    Positive-sentiment reward from a public classifier
  scripts/
    run_sft.py
    run_dpppo.py
    evaluate_imdb.py
  tests/
    test_core.py
```

It avoids TRL, YAML configs, summarization code, and custom monitoring layers.
The only required runtime stack is PyTorch, Transformers, Datasets, PEFT, tqdm,
and Opacus for privacy accounting. The trainer uses a simple manual DP-SGD step
for PPO minibatches, so the training code is easy to inspect.

## Install

From this directory:

```bash
pip install -r requirements.txt
```

## Run IMDb

Stage 1: supervised fine-tuning on the D1 half of IMDb:

```bash
python scripts/run_sft.py \
  --model_name gpt2 \
  --save_dir outputs/imdb_sft \
  --batch_size 4 \
  --epochs 1
```

Stage 2: DP-PPO on the disjoint D3 half:

```bash
python scripts/run_dpppo.py \
  --policy_init outputs/imdb_sft \
  --save_dir outputs/imdb_dpppo \
  --batch_size 256 \
  --mini_batch_size 16 \
  --privacy_enabled \
  --ppo_epochs 1 \
  --target_epsilon 4 \
  --max_grad_norm 1.0
```

For a quick smoke run, add `--max_train_samples 32 --max_steps 1` to both
training commands and reduce `--max_new_tokens`.

Evaluate positive sentiment reward on held-out IMDb prefixes:

```bash
python scripts/evaluate_imdb.py \
  --model_path outputs/imdb_dpppo \
  --max_eval_samples 256 \
  --jsonl_path outputs/imdb_dpppo/eval_samples.jsonl
```

## Notes

- The default dataset argument `imdb` is mapped to `stanfordnlp/imdb` with a
  fallback to the legacy short name.
- IMDb uses an external public sentiment classifier, so this path does not train
  a reward model.
- When privacy is enabled, `ppo_epochs` is forced to `1`, matching the DP-PPO
  paper's privacy-accounting simplification.
- If `--target_epsilon` is set and Opacus is installed, the script uses Opacus
  to estimate the needed noise multiplier. Otherwise it falls back to a small
  RDP approximation and records that result in the privacy JSON.

## Tests

```bash
python -m unittest discover -s tests -v
```
