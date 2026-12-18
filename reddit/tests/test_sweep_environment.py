from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform == "win32" and pathlib.Path(sys.prefix).name == "reddit-gpt2",
                     "Requires the installed Windows reddit-gpt2 Conda environment")
class SweepEnvironmentTests(unittest.TestCase):
    def dry_run(self, directory):
        return subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
             str(PROJECT_ROOT / "scripts/run_grpo_epsilons.ps1"),
             "-SaveRoot", directory, "-DryRun"],
            capture_output=True, text=True, errors="replace", timeout=90,
        )

    def test_default_uses_reddit_conda_python_and_allows_empty_failed_output(self):
        with tempfile.TemporaryDirectory() as directory:
            (pathlib.Path(directory) / "gpt2_dprankgrpo_eps1").mkdir()
            result = self.dry_run(directory)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            normalized = result.stdout.lower().replace("\\", "/")
            self.assertIn(sys.executable.lower().replace("\\", "/"), normalized)
            self.assertEqual(normalized.count("--max_steps 2000"), 5)
            self.assertIn("--epsilon inf", normalized)

    def test_existing_result_is_preserved_and_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            result_dir = pathlib.Path(directory) / "gpt2_dprankgrpo_eps1"
            result_dir.mkdir()
            marker = result_dir / "adapter_config.json"
            marker.write_text("{}", encoding="utf-8")
            result = self.dry_run(directory)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(marker.read_text(encoding="utf-8"), "{}")


if __name__ == "__main__":
    unittest.main()
