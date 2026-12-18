from __future__ import annotations

import pathlib
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from check_eval_environment import check_dependencies


class EvaluationEnvironmentTests(unittest.TestCase):
    def test_missing_evaluate_has_actionable_error(self):
        with patch("check_eval_environment.importlib.util.find_spec",
                   side_effect=lambda name: None if name == "evaluate" else object()):
            with self.assertRaisesRegex(RuntimeError, "evaluate.*PYTHON_BIN"):
                check_dependencies()

    def test_complete_environment_passes(self):
        with patch("check_eval_environment.importlib.util.find_spec", return_value=object()):
            check_dependencies()


if __name__ == "__main__":
    unittest.main()
