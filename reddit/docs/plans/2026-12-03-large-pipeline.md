# Reddit GPT-2 Large pipeline

Provide a dedicated Bash entry point for Large SFT, reward training,
epsilon 1/2/4/8/inf GRPO, and evaluation of the 20 intermediate checkpoints.
Keep the existing 2000/500 training schedule, batch size 1, group size 4,
and 200 unique validation posts selected with seed 42.

- Extend shared model configuration to gpt2-large without changing Medium
  defaults. Allow an explicit BASE_MODEL for local pretrained weights.
- Add run_gpt2_large_pipeline.sh, isolating all checkpoints under
  checkpoints/gpt2_large_pipeline, choosing the local IMDb GPT-2 Large
  pretrained model when present, and selecting the dedicated Reddit Python.
- Support full execution, --train-only, --eval-only, and --dry-run. Check
  evaluation dependencies before training and stop if a stage fails.
- Verify real Bash orchestration with disposable fake training/evaluation
  processes, failure propagation, dry-run behavior, and all regressions.
- Document PowerShell commands invoking Bash. Do not launch long GPU work;
  actual Large peak VRAM has not been validated on the 8GB laptop GPU.
