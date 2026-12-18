# Reddit epsilon sweep

Run epsilon 1, 2, 4, 8, and inf sequentially. Each run starts independently
from checkpoints/sft with checkpoints/sft as its fixed reference and
checkpoints/reward as its reward model. Use batch size 1, group size 4,
bfloat16, seed 42, and 2000 optimizer updates. Infinite epsilon keeps
rank advantages with zero ranking noise.

Implementation plan:

- Add a failing CPU training-loop test for periodic saves after optimizer
  updates, including the last step and disabled saving.
- Add --save_every_steps to run_grpo.py and GRPOConfig; save the policy
  adapter and tokenizer to checkpoint-step-N from the existing training loop.
- Add a PowerShell launcher matching the IMDb sequential sweep pattern,
  with preflight checks, per-epsilon logs, isolated output directories,
  failure propagation, and a dry-run option.
- Document the terminal command and output layout in README.md.
- Run the existing tests, new checkpoint tests, script syntax validation,
  and a dry run. Do not launch the long experiment while writing the script.

No optimizer resume is added: intermediate checkpoints support evaluation
and weight loading, just like the IMDb script's model checkpoints.

Batch evaluation extension:

- Evaluate all 5 x 4 intermediate checkpoints with identical first 200
  validation samples and seed 42, batch size 1, greedy generation.
- Export individual JSONL samples and structured JSON summaries, then
  aggregate CSV/text with explicit missing and failed statuses.
- Reuse a shared PowerShell runtime selector so training and evaluation
  both use the dedicated Conda Python and disable user site-packages.
- Verify launcher success/failure/missing behavior with a disposable child
  process, structured output round trips, context-length limits, and the
  existing regression tests; do not start a long GPU evaluation implicitly.

Bash launcher conversion (2026-12-01):

- Provide .sh training, evaluation, and shared runtime scripts with the
  same defaults and isolated results, using IMDb-style environment overrides.
- Use a standard-library Python summary writer for the Bash evaluation CSV
  and text report; refresh summaries after each checkpoint.
- Verify actual Git Bash subprocesses, paths, stderr/failure propagation,
  and all existing tests. Preserve the old launchers for existing callers.
