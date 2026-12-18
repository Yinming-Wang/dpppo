from __future__ import annotations

import csv
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

from test_bash_launchers import BASH, PROJECT_ROOT


@unittest.skipUnless(BASH, "Bash is required")
class LargePipelineTests(unittest.TestCase):
    def run_pipeline(self, root, *, fail_script="", options=()):
        driver = root / "fake_large.py"
        driver.write_text(
            "import json,os,pathlib,sys\n"
            "script=sys.argv[1]; args=sys.argv[2:]\n"
            "with open(os.environ['FAKE_TRACE'],'a') as stream: stream.write(json.dumps([script,args])+'\\n')\n"
            "if script.endswith(os.environ.get('FAIL_SCRIPT') or 'never-fail'): sys.exit(9)\n"
            "def save(path):\n"
            " path.mkdir(parents=True,exist_ok=True)\n"
            " (path/'adapter_config.json').write_text(json.dumps({'base_model_name_or_path':'gpt2-large'}))\n"
            " (path/'tokenizer_config.json').write_text('{}')\n"
            " (path/'adapter_model.safetensors').write_text('weights')\n"
            "if script.endswith('evaluation.py'):\n"
            " out=pathlib.Path(args[args.index('--out_jsonl')+1]); out.parent.mkdir(parents=True,exist_ok=True)\n"
            " out.write_text('{}\\n')\n"
            " out.with_suffix('.summary.json').write_text(json.dumps(dict(samples=200,average_reward=0.2,rouge1=0.3,"
            "rouge2=0.1,rougeL=0.2,unique_prompts=200,sample_selection='unique_random',sample_fingerprint='same-posts')))\n"
            "else:\n"
            " out=pathlib.Path(args[args.index('--save_dir')+1]); save(out)\n"
            " if script.endswith('run_reward.py'): (out/'reward_model.pt').write_text('reward')\n"
            " if script.endswith('run_grpo.py'):\n"
            "  for step in [100,200,300,400,500]: save(out/f'checkpoint-step-{step}')\n",
            encoding="utf-8",
        )
        shim = root / "fake_python.sh"
        shim.write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\n'
            'if [[ "${1:-}" == -u ]]; then shift; exec "$REAL_PYTHON" "$FAKE_DRIVER" "$@"; fi\n'
            'exec "$REAL_PYTHON" "$@"\n', encoding="utf-8", newline="\n",
        )
        shim.chmod(0o755)
        env = dict(os.environ, PYTHON_BIN=shim.as_posix(), REAL_PYTHON=sys.executable.replace('\\', '/'),
                   FAKE_DRIVER=driver.as_posix(), FAKE_TRACE=(root / "calls.jsonl").as_posix(),
                   FAIL_SCRIPT=fail_script, LARGE_ROOT=(root / "large").as_posix(),
                   LARGE_OUT_ROOT=(root / "results").as_posix(), LARGE_LOG_ROOT=(root / "logs").as_posix(),
                   LARGE_BASE_MODEL="gpt2-large", MODEL_SIZE="gpt2-medium",
                   MODEL_PREFIX="gpt2_medium_dprankgrpo", SFT_DIR="checkpoints/gpt2_medium_sft",
                   REWARD_MODEL_PATH="checkpoints/gpt2_medium_reward")
        result = subprocess.run([BASH, "scripts/run_gpt2_large_pipeline.sh", *options],
                                cwd=PROJECT_ROOT, env=env, capture_output=True, text=True,
                                errors="replace", timeout=150)
        trace = root / "calls.jsonl"
        calls = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
        return result, calls

    def test_large_runs_complete_training_then_twenty_five_evaluations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            result, calls = self.run_pipeline(root)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual([pathlib.Path(script).name for script, _ in calls],
                             ["run_sft.py", "run_reward.py"] + ["run_grpo.py"] * 5 + ["evaluation.py"] * 25)
            for _, args in calls[:2]:
                self.assertEqual(args[args.index("--model_name") + 1], "gpt2-large")
            for _, args in calls[2:7]:
                self.assertIn("gpt2_large_sft", args[args.index("--policy_init") + 1])
                self.assertIn("gpt2_large_reward", args[args.index("--reward_model_dir") + 1])
                self.assertEqual(args[args.index("--max_steps") + 1], "500")
                self.assertEqual(args[args.index("--save_every_steps") + 1], "100")
            self.assertEqual({args[args.index("--epsilon") + 1] for _, args in calls[2:7]},
                             {"1", "2", "4", "8", "inf"})
            with (root / "results/summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 25)
            self.assertEqual({int(row["step"]) for row in rows}, {100, 200, 300, 400, 500})
            self.assertTrue(all(row["model"] == "gpt2-large" and row["status"] == "ok" for row in rows))
            self.assertTrue(all("gpt2_large_dprankgrpo_eps" in row["model_path"] for row in rows))

    def test_failed_reward_stage_stops_before_grpo_and_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            result, calls = self.run_pipeline(root, fail_script="run_reward.py")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual([pathlib.Path(script).name for script, _ in calls], ["run_sft.py", "run_reward.py"])
            self.assertFalse((root / "results").exists())

    def test_dry_run_creates_no_models_or_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            result, calls = self.run_pipeline(root, options=("--dry-run",))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(calls, [])
            self.assertEqual(result.stdout.count("--epsilon inf"), 1)
            self.assertEqual(result.stdout.count("--model_path"), 25)
            self.assertFalse((root / "large").exists())
            self.assertFalse((root / "results").exists())

    def test_train_only_then_eval_only_reuses_large_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            trained, calls = self.run_pipeline(root, options=("--train-only",))
            self.assertEqual(trained.returncode, 0, trained.stdout + trained.stderr)
            self.assertEqual(len(calls), 7)
            self.assertFalse((root / "results").exists())
            evaluated, calls = self.run_pipeline(root, options=("--eval-only",))
            self.assertEqual(evaluated.returncode, 0, evaluated.stdout + evaluated.stderr)
            self.assertEqual(len(calls), 32)
            self.assertTrue(all(pathlib.Path(s).name == "evaluation.py" for s, _ in calls[7:]))


if __name__ == "__main__":
    unittest.main()
