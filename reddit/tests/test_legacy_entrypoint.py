from __future__ import annotations

import pathlib
import unittest


class LegacyEntrypointTests(unittest.TestCase):
    def test_test_grpo_delegates_to_supported_evaluator(self) -> None:
        project_root = pathlib.Path(__file__).resolve().parents[1]
        source = (project_root / "scripts" / "test_grpo.py").read_text(encoding="utf-8")
        self.assertIn("from evaluation import main", source)
        self.assertNotIn('else "train"', source)


if __name__ == "__main__":
    unittest.main()
