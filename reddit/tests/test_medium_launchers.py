from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

from test_bash_launchers import BASH, PROJECT_ROOT


@unittest.skipUnless(BASH, "Bash is required")
class MediumLauncherTests(unittest.TestCase):
    def test_medium_training_prepares_sft_reward_then_five_independent_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            trace = root / "calls.jsonl"
            driver = root / "fake_training.py"
            driver.write_text(
                "import json,os,pathlib,sys\n"
                "script=sys.argv[1]; args=sys.argv[2:]\n"
                "with open(os.environ['FAKE_TRACE'],'a') as stream: stream.write(json.dumps([script,args])+'\\n')\n"
                "out=pathlib.Path(args[args.index('--save_dir')+1]); out.mkdir(parents=True,exist_ok=True)\n"
                "(out/'adapter_config.json').write_text(json.dumps({'base_model_name_or_path':'gpt2-medium'}))\n"
                "(out/'adapter_model.safetensors').write_text('weights')\n"
                "(out/'tokenizer_config.json').write_text('{}')\n"
                "if script.endswith('run_reward.py'): (out/'reward_model.pt').write_text('reward')\n"
                "if script.endswith('run_grpo.py'):\n"
                "  final=out/'checkpoint-step-2000'; final.mkdir()\n"
                "  (final/'adapter_config.json').write_text('{}')\n",
                encoding="utf-8",
            )
            shim = root / "fake_python.sh"
            shim.write_text(
                '#!/usr/bin/env bash\nset -euo pipefail\n'
                'if [[ "${1:-}" == -u ]]; then shift; exec "$REAL_PYTHON" "$FAKE_TRAIN_DRIVER" "$@"; fi\n'
                'exec "$REAL_PYTHON" "$@"\n', encoding="utf-8", newline="\n",
            )
            shim.chmod(0o755)
            sft = root / "gpt2_medium_sft"
            reward = root / "gpt2_medium_reward"
            env = dict(os.environ, PYTHON_BIN=shim.as_posix(), REAL_PYTHON=sys.executable.replace('\\', '/'),
                       FAKE_TRAIN_DRIVER=driver.as_posix(), FAKE_TRACE=trace.as_posix(),
                       SFT_DIR=sft.as_posix(), REWARD_MODEL_PATH=reward.as_posix(),
                       SAVE_ROOT=(root / "checkpoints").as_posix(), LOG_ROOT=(root / "logs").as_posix())
            env.pop("MODEL_SIZE", None)
            env.pop("MODEL_PREFIX", None)
            result = subprocess.run([BASH, "scripts/run_grpo_epsilons.sh"], cwd=PROJECT_ROOT,
                                    env=env, capture_output=True, text=True, errors="replace", timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            calls = [json.loads(line) for line in trace.read_text().splitlines()]
            self.assertEqual([pathlib.Path(s).name for s, _ in calls],
                             ["run_sft.py", "run_reward.py"] + ["run_grpo.py"] * 5)
            for _, args in calls[:2]:
                self.assertEqual(args[args.index("--model_name") + 1], "gpt2-medium")
                self.assertEqual(args[args.index("--batch_size") + 1], "1")
            self.assertEqual([args[args.index("--epsilon") + 1] for _, args in calls[2:]],
                             ["1", "2", "4", "8", "inf"])
            for _, args in calls[2:]:
                self.assertEqual(pathlib.Path(args[args.index("--policy_init") + 1]), sft)
                self.assertEqual(pathlib.Path(args[args.index("--ref_model") + 1]), sft)
                self.assertEqual(pathlib.Path(args[args.index("--reward_model_dir") + 1]), reward)
                self.assertIn("gpt2_medium_dprankgrpo_eps", args[args.index("--save_dir") + 1])
                self.assertEqual(args[args.index("--max_steps") + 1], "2000")
                self.assertEqual(args[args.index("--save_every_steps") + 1], "500")

    def test_medium_eval_dry_run_uses_medium_reward_and_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, PYTHON_BIN=sys.executable.replace('\\', '/'),
                       OUT_ROOT=(pathlib.Path(directory) / "results").as_posix())
            for name in ("MODEL_SIZE", "MODEL_PREFIX", "REWARD_MODEL_PATH"):
                env.pop(name, None)
            result = subprocess.run([BASH, "scripts/eval_grpo_checkpoints.sh", "--dry-run"],
                                    cwd=PROJECT_ROOT, env=env, capture_output=True, text=True,
                                    errors="replace", timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stdout.count("--model_path checkpoints/gpt2_medium_dprankgrpo_eps"), 20)
            self.assertEqual(result.stdout.count("--reward_model_path checkpoints/gpt2_medium_reward"), 20)
            self.assertEqual(result.stdout.count("--sample_selection unique_random"), 20)

    def test_medium_rejects_small_sft_before_starting_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            sft = root / "wrong_sft"
            sft.mkdir()
            (sft / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "gpt2"}))
            (sft / "adapter_model.safetensors").write_text("weights")
            (sft / "tokenizer_config.json").write_text("{}")
            env = dict(os.environ, MODEL_SIZE="gpt2-medium",
                       PYTHON_BIN=sys.executable.replace('\\', '/'), SFT_DIR=sft.as_posix(),
                       REWARD_MODEL_PATH=(root / "reward").as_posix(),
                       SAVE_ROOT=(root / "checkpoints").as_posix())
            result = subprocess.run([BASH, "scripts/run_grpo_epsilons.sh", "--dry-run"],
                                    cwd=PROJECT_ROOT, env=env, capture_output=True, text=True,
                                    errors="replace", timeout=90)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Wrong base model", result.stdout + result.stderr)
            self.assertFalse((root / "checkpoints").exists())


if __name__ == "__main__":
    unittest.main()
