# DP-PPO speed patch (2026-12-18)

Drop-in replacements for the Reddit DP-PPO reproduction code (`dpppo_portable_20261217`).
The files are under `speed_patch/` to avoid clashing with the existing `DPPPO/`
IMDb scaffold on case-insensitive filesystems.

## How to apply on the 4090 machine

After extracting the portable bundle, overlay these files onto the matching
relative paths:

```bash
cp speed_patch/dpppo/ppo.py                      /path/to/dpppo_portable_20261217/dpppo/ppo.py
cp speed_patch/dpppo/train.py                    /path/to/dpppo_portable_20261217/dpppo/train.py
cp speed_patch/reddit/reward/modeling_reward.py  /path/to/dpppo_portable_20261217/reddit/reward/modeling_reward.py
```

`check_bundle.py --hashes` will report modified hashes for these three files after
the overlay; that is expected.

## What changed

1. `ActorCritic.response_stats` (`dpppo/ppo.py`): runs the GPT-2 transformer body
   once and projects only response positions through the LM/value heads, instead
   of materializing full-vocabulary logits over the prompt and all hidden layers.
   Numerically identical to the old path (verified max-abs-diff 0.0).
2. `dpppo/train.py`: enables TF32 matmuls on CUDA (`torch.backends.cuda.matmul.allow_tf32`
   and cuDNN TF32), accelerating FP32 matmuls on RTX 4090. Set
   `DPPPO_DISABLE_TF32=1` to disable (strict FP32 reproducibility).
3. `RewardModel.forward` (`reddit/reward/modeling_reward.py`): skips the unused
   LM head and per-layer hidden-state tuple when the backbone is GPT-2; only the
   final hidden state is used. Numerically identical (max-abs-diff 0.0).

The DP-PPO math, Poisson sampling, per-example clipping, noise calibration,
checkpoint layout and CLI behavior are unchanged. All 13 DP-PPO unit tests pass.
