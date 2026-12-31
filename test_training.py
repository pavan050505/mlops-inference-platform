import json
import math
import subprocess
import sys
import unittest

import numpy as np
from sklearn.metrics import brier_score_loss

from app import SensorReading
from training import (
    FEATURES, MODEL_VERSION, SAMPLE_COUNT, SEED,
    evaluate_model, generate_dataset, split_indices, train_demo_model,
)


class TrainingTests(unittest.TestCase):
    def test_deterministic_stratified_split_is_disjoint(self):
        x, y = generate_dataset()
        self.assertEqual(x.shape, (SAMPLE_COUNT, len(FEATURES)))
        train, holdout = split_indices(y)
        self.assertEqual((len(train), len(holdout)), (1200, 300))
        self.assertEqual(len(np.intersect1d(train, holdout)), 0)
        np.testing.assert_array_equal(
            np.sort(np.concatenate([train, holdout])), np.arange(SAMPLE_COUNT)
        )
        self.assertLess(abs(y[train].mean() - y[holdout].mean()), 0.01)
        for actual, expected in zip(split_indices(y), (train, holdout)):
            np.testing.assert_array_equal(actual, expected)

    def test_scaler_fitted_only_on_training_and_feature_order(self):
        x, y = generate_dataset()
        train, _ = split_indices(y)
        scaler = train_demo_model().named_steps["scale"]
        self.assertEqual(scaler.n_samples_seen_, len(train))
        np.testing.assert_allclose(scaler.mean_, x[train].mean(axis=0))
        reading = SensorReading(temperature_c=80, vibration_mm_s=7, pressure_bar=4)
        self.assertEqual(FEATURES, ("temperature_c", "vibration_mm_s", "pressure_bar"))
        self.assertEqual(reading.as_row(), [80, 7, 4])

    def test_report_metadata_metrics_and_baseline(self):
        report = evaluate_model()
        self.assertEqual(report["dataset_kind"], "synthetic")
        self.assertEqual(report["seed"], SEED)
        self.assertEqual(report["model_version"], MODEL_VERSION)
        self.assertEqual(report["features"], list(FEATURES))
        self.assertEqual(report["samples"], {"total": 1500, "training": 1200, "holdout": 300})
        for group in ("metrics", "constant_baseline", "prevalence"):
            for value in report[group].values():
                self.assertTrue(math.isfinite(value))
                self.assertTrue(0 <= value <= 1)
        _, y = generate_dataset()
        train, holdout = split_indices(y)
        prevalence = y[train].mean()
        self.assertAlmostEqual(report["constant_baseline"]["probability"], prevalence)
        self.assertAlmostEqual(report["constant_baseline"]["roc_auc"], 0.5)
        self.assertAlmostEqual(report["constant_baseline"]["brier_score"],
                               brier_score_loss(y[holdout], np.full(len(holdout), prevalence)))
        self.assertEqual(report, evaluate_model())

    def test_cli_outputs_valid_json(self):
        output = subprocess.check_output([sys.executable, "-m", "training"], text=True)
        self.assertEqual(json.loads(output), evaluate_model())


if __name__ == "__main__":
    unittest.main()
