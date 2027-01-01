"""Integration coverage for explicit artifact-backed API startup."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app import MODEL_VERSION, app
from model_artifact import MAX_ARTIFACT_BYTES, export_artifact
from test_app import LOW, HIGH


class ArtifactServingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "model.json"
        self.artifact = export_artifact()

    def write_artifact(self, artifact=None):
        self.path.write_text(json.dumps(self.artifact if artifact is None else artifact),
                             encoding="utf-8")

    def test_demo_and_artifact_api_parity_without_refitting(self):
        readings = {"readings": [LOW, HIGH]}
        with patch.dict(os.environ, {}, clear=True), TestClient(app) as demo:
            demo_result = demo.post("/v1/predict", json=readings).json()
            self.assertEqual(demo.get("/ready").json()["model_source"], "synthetic_demo")
        self.write_artifact()
        with patch.dict(os.environ, {"MODEL_ARTIFACT_PATH": str(self.path)}), \
                patch("app.train_demo_model", side_effect=AssertionError("unexpected fit")), \
                TestClient(app) as client:
            self.assertEqual(client.get("/ready").json(), {
                "status": "ready", "model_version": MODEL_VERSION, "model_source": "artifact",
            })
            response = client.post("/v1/predict", json=readings)
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(result["model_version"], MODEL_VERSION)
            np.testing.assert_allclose(
                [p["probability"] for p in result["predictions"]],
                [p["probability"] for p in demo_result["predictions"]], rtol=1e-10,
            )
            self.assertEqual([p["predicted_failure"] for p in result["predictions"]],
                             [p["predicted_failure"] for p in demo_result["predictions"]])
        self.assertIsNone(app.state.model)
        self.assertIsNone(app.state.model_source)

    def assert_startup_fails(self):
        with patch.dict(os.environ, {"MODEL_ARTIFACT_PATH": str(self.path)}), \
                patch("app.train_demo_model", side_effect=AssertionError("unexpected fit")):
            with self.assertRaisesRegex(RuntimeError, "Configured model artifact"):
                with TestClient(app):
                    self.fail("Invalid artifact must prevent readiness")
        self.assertIsNone(app.state.model)

    def test_missing_artifact_fails_startup(self):
        self.assert_startup_fails()

    def test_malformed_json_fails_startup(self):
        self.path.write_text("{broken", encoding="utf-8")
        self.assert_startup_fails()

    def test_incompatible_version_fails_startup(self):
        self.artifact["model_version"] = "unknown"
        self.write_artifact()
        self.assert_startup_fails()

    def test_oversized_artifact_fails_startup(self):
        self.path.write_bytes(b" " * (MAX_ARTIFACT_BYTES + 1))
        self.assert_startup_fails()

    def test_unsafe_numeric_artifact_fails_startup(self):
        self.artifact["parameters"]["scale"][0] = 1e-308
        self.write_artifact()
        self.assert_startup_fails()

    def test_directory_path_fails_startup(self):
        self.path = self.path.parent
        self.assert_startup_fails()


if __name__ == "__main__":
    unittest.main()
