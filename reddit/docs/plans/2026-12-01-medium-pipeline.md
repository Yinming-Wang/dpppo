# Reddit GPT-2 Medium training and evaluation

Switch the Bash launchers' default model to gpt2-medium while preserving
Small checkpoints and evaluation results. Keep epsilon 1,2,4,8,inf,
2000 updates per epsilon, intermediate saves every 500 updates, and the
same 200 unique validation posts with seed 42.

- Share model-name, SFT, reward, and output-prefix configuration between
  training and evaluation; MODEL_SIZE=gpt2 retains Small compatibility.
- Train missing Medium SFT and reward models in separate processes before
  the sequential GRPO runs. Reuse complete matching checkpoints; reject
  wrong base models or incomplete nonempty outputs before GPU work.
- Save Medium checkpoints and logs to gpt2_medium-specific paths.
- Pass the model name and checkpoint prefix into structured result
  aggregation, including a model column in the CSV summary.
- Test actual Bash subprocess orchestration with disposable fake training
  processes, Medium evaluation command previews, wrong-model rejection,
  summary paths, and the existing Small regressions. Do not start real
  training while editing scripts; provide PowerShell commands invoking Bash.
