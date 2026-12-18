# Diverse Reddit evaluation

Keep the 200-sample count, seed 42, validation split, generation settings,
and 20-checkpoint matrix. Change sampling to deduplicate whitespace-normalized
post text, keep the first valid chosen reference per post, and select uniformly
with an isolated seeded RNG. Use the same ordered sample/reference pairs for
every checkpoint. Preserve the first-row selection as an explicit legacy mode.

Implementation and verification:

- Add sampling tests for duplicate-weight independence, unique posts,
  deterministic seeds, reference choice, and RNG isolation.
- Add the selection argument to evaluation and the Bash launcher.
- Store unique-post counts, stable prompt IDs, and an ordered sample/reference
  fingerprint in JSON; include sampling metadata in the CSV summary and reject
  fingerprint mismatches across checkpoints.
- Verify 200 unique samples from the 6704-post local validation pool without
  loading any policy; run all regression tests and a Bash command preview.
- Provide the Bash command for reevaluation into a fresh output directory.
