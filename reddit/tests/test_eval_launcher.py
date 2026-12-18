from __future__ import annotations

import csv
import pathlib
import subprocess
import sys
import tempfile
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform == "win32", "PowerShell launcher requires Windows")
class EvaluationLauncherTests(unittest.TestCase):
    def test_sweep_records_success_missing_and_failed_without_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            checkpoints = root / "checkpoints"
            for epsilon in ("1", "2"):
                model = checkpoints / f"gpt2_dprankgrpo_eps{epsilon}" / "checkpoint-step-500"
                model.mkdir(parents=True)
                (model / "adapter_config.json").write_text("{}")
                (model / "adapter_model.safetensors").write_bytes(b"test")
                (model / "tokenizer_config.json").write_text("{}")
            # A real child process simulates evaluation results without loading models.
            driver = root / "fake_eval.py"
            driver.write_text(
                "import json,pathlib,sys\n"
                "args=sys.argv[1:]\n"
                "model=args[args.index('--model_path')+1]\n"
                "print('stderr warning',file=sys.stderr)\n"
                "if 'eps2' in model: sys.exit(3)\n"
                "out=pathlib.Path(args[args.index('--out_jsonl')+1])\n"
                "out.parent.mkdir(parents=True,exist_ok=True)\n"
                "out.write_text('{}\\n')\n"
                "out.with_suffix('.summary.json').write_text(json.dumps(dict(samples=200,"
                "average_reward=0.4,rouge1=0.3,rouge2=0.2,rougeL=0.25)))\n",
                encoding="utf-8",
            )
            shim = root / "fake-python.cmd"
            shim.write_text(f'@"{sys.executable}" "{driver}" %*\r\n', encoding="utf-8")
            output = root / "results"
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                 str(PROJECT_ROOT / "scripts/eval_grpo_checkpoints.ps1"),
                 "-PythonBin", str(shim), "-CheckpointRoot", str(checkpoints),
                 "-OutRoot", str(output)],
                capture_output=True, text=True, errors="replace", timeout=90,
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((output / "summary.csv").is_file(), result.stdout + result.stderr)
            with (output / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 20)
            self.assertEqual(rows[0]["status"], "ok")
            self.assertAlmostEqual(float(rows[0]["average_reward"]), 0.4)
            self.assertEqual(rows[1]["status"], "missing_checkpoint")
            self.assertEqual(rows[4]["status"], "eval_failed")
            self.assertEqual(rows[-1]["epsilon"], "inf")
            self.assertEqual(rows[-1]["step"], "2000")
            self.assertEqual(rows[4]["average_reward"], "")


if __name__ == "__main__":
    unittest.main()
