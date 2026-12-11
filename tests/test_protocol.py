from __future__ import annotations

import csv
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ProtocolTests(unittest.TestCase):
    FIXED_THRESHOLD_BACKENDS = (
        "experiments/april/train_general.py",
        "experiments/april/train_additional_512.py",
        "experiments/april/train_additional_224.py",
        "experiments/mamba/train_512.py",
    )

    def test_formal_schedule(self):
        with (ROOT / "configs" / "Model_Configuration.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 36)
        for row in rows:
            with self.subTest(model=row["Model"]):
                self.assertEqual(row["Seed"], "random")
                self.assertEqual(row["Maximum epochs"], "600")
                self.assertEqual(row["Early stopping patience"], "15")
                self.assertEqual(row["Warmup epochs"], "10")
                self.assertEqual(row["Validation frequency"], "Every epoch")

    def test_fixed_evaluation_threshold(self):
        prohibited = (
            "THRESHOLD_SELECTION_METRIC",
            "THRESHOLDS =",
            "def search_thresholds(",
            "def choose_best_threshold(",
            '"selected_threshold"',
            '"val_at_selected_threshold"',
        )
        for relative_path in self.FIXED_THRESHOLD_BACKENDS:
            source = (ROOT / relative_path).read_text(encoding="utf-8")
            for marker in prohibited:
                self.assertNotIn(marker, source, f"{marker!r} remains in {relative_path}")
            self.assertIn('"threshold_policy": "fixed"', source)
            self.assertIn("BALANCE_POSITIVE_IMAGES = False", source)

        segformer_eval = (
            ROOT / "evaluation/native/evaluate_segformer_b2.py"
        ).read_text(encoding="utf-8")
        self.assertIn("FIXED_THRESHOLD = 0.5", segformer_eval)
        self.assertNotIn("checkpoint.get(\"best_threshold\"", segformer_eval)


if __name__ == "__main__":
    unittest.main()
