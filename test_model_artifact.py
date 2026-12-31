import copy
import json
import unittest

import numpy as np

from model_artifact import export_artifact, load_artifact
from training import FEATURES, generate_dataset, split_indices, train_demo_model


class ModelArtifactTests(unittest.TestCase):
    def test_json_round_trip_and_holdout_parity(self):
        payload = export_artifact()
        self.assertEqual(payload, export_artifact())
        persisted = json.loads(json.dumps(payload, allow_nan=False))
        model = load_artifact(persisted)
        x, y = generate_dataset()
        _, holdout = split_indices(y)
        np.testing.assert_allclose(
            model.predict_proba(x[holdout]),
            train_demo_model().predict_proba(x[holdout]),
            rtol=1e-12, atol=1e-12,
        )

    def test_metadata_rejection(self):
        for change in (
            {"schema_version": 999},
            {"model_version": "unexpected"},
            {"features": list(reversed(FEATURES))},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_artifact({**export_artifact(), **change})

    def test_parameter_rejection(self):
        for key, value in (
            ("mean", [1, 2]),
            ("mean", ["1", 2, 3]),
            ("coefficients", [float("nan"), 0, 0]),
            ("scale", [1, 0, 1]),
            ("intercept", float("inf")),
        ):
            payload = copy.deepcopy(export_artifact())
            payload["parameters"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                load_artifact(payload)

    def test_predict_input_shape_and_finiteness(self):
        model = load_artifact(export_artifact())
        for invalid in ([1, 2, 3], [[1, 2]], [[1, 2, float("nan")]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                model.predict_proba(invalid)
