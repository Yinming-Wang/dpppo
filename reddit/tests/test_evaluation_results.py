from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import types
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluation import generation_prompt_limit, write_evaluation_results
from summarize_evaluations import summarize


class EvaluationResultTests(unittest.TestCase):
    def test_structured_outputs_preserve_samples_and_full_precision_metrics(self):
        records = [{"sample_id": i, "prompt": "帖子", "generation": "摘要",
                    "reference": "参考", "reward": reward}
                   for i, reward in enumerate((0.2, 0.6))]
        rouge = {"rouge1": 0.123456789, "rouge2": 0.1, "rougeL": 0.2}
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "nested/eval_results.jsonl"
            write_evaluation_results(path, records, model_path="checkpoint",
                                     reward_model_path="reward", split="validation",
                                     seed=42, max_new_tokens=128, rouge_results=rouge)
            loaded = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(loaded, records)
            summary = json.loads(path.with_suffix(".summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["samples"], 2)
            self.assertAlmostEqual(summary["average_reward"], 0.4)
            self.assertEqual(summary["rouge1"], rouge["rouge1"])
            self.assertEqual(summary["split"], "validation")
            self.assertEqual(summary["seed"], 42)
            self.assertEqual(summary["sample_selection"], "unique_random")
            self.assertEqual(summary["unique_prompts"], 1)
            self.assertEqual(len(summary["sample_fingerprint"]), 64)

    def test_generation_reserves_space_inside_gpt2_context(self):
        model = types.SimpleNamespace(config=types.SimpleNamespace(n_positions=1024))
        self.assertEqual(generation_prompt_limit(model, 128), 512)
        self.assertEqual(generation_prompt_limit(model, 800), 224)
        with self.assertRaises(ValueError):
            generation_prompt_limit(model, 1024)

    def test_summary_rejects_results_from_different_sample_sets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for step, fingerprint in ((500, "same-posts"), (1000, "different-posts")):
                run = root / "epsilon_1" / f"step_{step}"
                run.mkdir(parents=True)
                (run / "eval_results.status").write_text("ok\n", encoding="utf-8")
                (run / "eval_results.summary.json").write_text(json.dumps({
                    "samples": 200, "average_reward": 0.1,
                    "rouge1": 0.3, "rouge2": 0.1, "rougeL": 0.2,
                    "sample_selection": "unique_random", "unique_prompts": 200,
                    "sample_fingerprint": fingerprint,
                }), encoding="utf-8")
            rows, _ = summarize(root, pathlib.Path("checkpoints"))
            self.assertEqual(rows[0]["status"], "ok")
            self.assertEqual(rows[0]["unique_prompts"], 200)
            self.assertEqual(rows[1]["status"], "summary_error")
            self.assertEqual(rows[1]["average_reward"], "")

    def test_medium_summary_labels_model_and_checkpoint_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            rows, report = summarize(pathlib.Path(directory), pathlib.Path("checkpoints"),
                                     model_size="gpt2-medium")
            self.assertEqual(rows[0]["model"], "gpt2-medium")
            self.assertIn("gpt2_medium_dprankgrpo_eps1", rows[0]["model_path"])
            self.assertIn("Model: gpt2-medium", report)


if __name__ == "__main__":
    unittest.main()
