import unittest

import numpy as np
from fastapi.testclient import TestClient

from app import MODEL_VERSION, SensorReading, app, train_demo_model

LOW = {"temperature_c": 35, "vibration_mm_s": 1, "pressure_bar": 8}
HIGH = {"temperature_c": 105, "vibration_mm_s": 20, "pressure_bar": 3}


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_health_and_readiness(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/ready").json()["model_version"], MODEL_VERSION)

    def test_batch_prediction_and_risk_order(self):
        response = self.client.post("/v1/predict", json={"readings": [LOW, HIGH]})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["model_version"], MODEL_VERSION)
        low, high = body["predictions"]
        self.assertTrue(0 <= low["probability"] < high["probability"] <= 1)
        self.assertFalse(low["predicted_failure"])
        self.assertTrue(high["predicted_failure"])

    def test_bad_sensor_data(self):
        reading = {**LOW, "vibration_mm_s": -1}
        self.assertEqual(self.client.post("/v1/predict", json={"readings": [reading]}).status_code, 422)

    def test_empty_and_oversized_batches_are_rejected(self):
        for readings in ([], [LOW] * 101):
            with self.subTest(count=len(readings)):
                self.assertEqual(self.client.post("/v1/predict", json={"readings": readings}).status_code, 422)

    def test_unknown_field_is_rejected(self):
        self.assertEqual(self.client.post("/v1/predict", json={"readings": [{**LOW, "unknown": 1}]}).status_code, 422)

    def test_model_training_is_reproducible(self):
        row = np.asarray([SensorReading(**LOW).as_row()])
        np.testing.assert_allclose(
            train_demo_model().predict_proba(row),
            train_demo_model().predict_proba(row),
        )


if __name__ == "__main__":
    unittest.main()
