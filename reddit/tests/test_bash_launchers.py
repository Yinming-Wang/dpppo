from __future__ import annotations

import csv
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
BASH = next((str(p) for p in [pathlib.Path('E:/Git/Git/bin/bash.exe'),
                              pathlib.Path('C:/Program Files/Git/bin/bash.exe')] if p.is_file()),
            shutil.which('bash'))


@unittest.skipUnless(BASH, 'Bash is required')
class BashLauncherTests(unittest.TestCase):
    def test_training_dry_run_has_five_independent_2000_step_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, MODEL_SIZE='gpt2', PYTHON_BIN=sys.executable.replace('\\', '/'),
                       SAVE_ROOT=directory.replace('\\', '/'), DRY_RUN='1')
            result = subprocess.run([BASH, 'scripts/run_grpo_epsilons.sh'], cwd=PROJECT_ROOT,
                                    env=env, capture_output=True, text=True,
                                    errors='replace', timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stdout.count('--max_steps 2000'), 5)
            self.assertEqual(result.stdout.count('--save_every_steps 500'), 5)
            self.assertEqual(result.stdout.count('--policy_init checkpoints/sft'), 5)
            self.assertIn('--epsilon inf', result.stdout)
            self.assertEqual(list(pathlib.Path(directory).iterdir()), [])

    def test_evaluation_records_success_missing_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            checkpoints = root / 'checkpoints'
            for epsilon in ('1', '2', '4'):
                model = checkpoints / f'gpt2_dprankgrpo_eps{epsilon}/checkpoint-step-500'
                model.mkdir(parents=True)
                for name in ('adapter_config.json', 'tokenizer_config.json', 'adapter_model.safetensors'):
                    (model / name).write_text('{}')
                (model / 'adapter_config.json').write_text(json.dumps({
                    'base_model_name_or_path': 'gpt2-medium' if epsilon == '4' else 'gpt2'
                }))
            driver = root / 'fake_eval.py'
            driver.write_text(
                "import json,pathlib,sys\n"
                "args=sys.argv[1:]\n"
                "assert args[args.index('--sample_selection')+1]=='unique_random'\n"
                "model=args[args.index('--model_path')+1]\n"
                "print('test warning',file=sys.stderr)\n"
                "if 'eps2' in model: sys.exit(3)\n"
                "out=pathlib.Path(args[args.index('--out_jsonl')+1])\n"
                "out.parent.mkdir(parents=True,exist_ok=True)\n"
                "out.write_text('{}\\n')\n"
                "out.with_suffix('.summary.json').write_text(json.dumps(dict(samples=200,"
                "average_reward=0.4,rouge1=0.3,rouge2=0.2,rougeL=0.25)))\n",
                encoding='utf-8',
            )
            shim = root / 'fake_python.sh'
            shim.write_text(
                '#!/usr/bin/env bash\nset -euo pipefail\n'
                'if [[ "${1:-}" == -u && "${2:-}" == scripts/evaluation.py ]]; then\n'
                '  shift 2\n  exec "$REAL_PYTHON" "$FAKE_EVAL_DRIVER" "$@"\n'
                'fi\nexec "$REAL_PYTHON" "$@"\n', encoding='utf-8', newline='\n',
            )
            shim.chmod(0o755)
            output = root / 'results'
            env = dict(os.environ, MODEL_SIZE='gpt2', PYTHON_BIN=shim.as_posix(), REAL_PYTHON=sys.executable.replace('\\', '/'),
                       FAKE_EVAL_DRIVER=driver.as_posix(), CHECKPOINT_ROOT=checkpoints.as_posix(),
                       OUT_ROOT=output.as_posix())
            result = subprocess.run([BASH, 'scripts/eval_grpo_checkpoints.sh'], cwd=PROJECT_ROOT,
                                    env=env, capture_output=True, text=True,
                                    errors='replace', timeout=120)
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue((output / 'summary.csv').is_file(), result.stdout + result.stderr)
            with (output / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 20)
            self.assertEqual(rows[0]['status'], 'ok')
            self.assertEqual(rows[1]['status'], 'missing_checkpoint')
            self.assertEqual(rows[4]['status'], 'eval_failed')
            self.assertEqual(rows[4]['average_reward'], '')
            self.assertEqual(rows[8]['status'], 'model_mismatch')
            self.assertEqual(rows[8]['average_reward'], '')
            self.assertAlmostEqual(float(rows[0]['average_reward']), 0.4)
            self.assertEqual(rows[-1]['epsilon'], 'inf')


if __name__ == '__main__':
    unittest.main()
