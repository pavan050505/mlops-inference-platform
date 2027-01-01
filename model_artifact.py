"""Export/load the demo model's numeric parameters as a versioned JSON artifact.

No executable serialization format is used. This format deliberately supports
only the fitted StandardScaler + binary LogisticRegression model in training.py.
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from itertools import product

import numpy as np

from training import FEATURES, MODEL_VERSION, evaluate_model, train_demo_model

SCHEMA_VERSION = 1
MAX_ARTIFACT_BYTES = 64 * 1024


def export_artifact() -> dict:
    """Create a deterministic JSON-safe artifact and evaluation manifest."""
    model = train_demo_model()
    scale = model.named_steps["scale"]
    classifier = model.named_steps["classifier"]
    if classifier.classes_.tolist() != [0, 1]:
        raise ValueError("Unexpected classifier labels")
    return {
        "schema_version": SCHEMA_VERSION,
        "model_version": MODEL_VERSION,
        "features": list(FEATURES),
        "evaluation": evaluate_model(),
        "parameters": {
            "mean": scale.mean_.tolist(),
            "scale": scale.scale_.tolist(),
            "coefficients": classifier.coef_[0].tolist(),
            "intercept": float(classifier.intercept_[0]),
        },
    }


def _vector(value: object, name: str) -> np.ndarray:
    if not isinstance(value, list) or len(value) != len(FEATURES):
        raise ValueError(f"Invalid {name} dimension")
    if any(type(item) not in (float, int) for item in value):
        raise ValueError(f"Invalid {name} values")
    vector = np.asarray(value, dtype=float)
    if not np.isfinite(vector).all():
        raise ValueError(f"Non-finite {name}")
    vector.setflags(write=False)
    return vector


@dataclass(frozen=True)
class NumericModel:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: float

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        rows = np.asarray(x, dtype=float)
        if rows.ndim != 2 or rows.shape[1] != len(FEATURES) or not np.isfinite(rows).all():
            raise ValueError("Expected a finite 2D feature matrix")
        logits = ((rows - self.mean) / self.scale) @ self.coefficients + self.intercept
        probability = np.exp(-np.logaddexp(0.0, -logits))
        return np.column_stack((1.0 - probability, probability))


def load_artifact(payload: dict) -> NumericModel:
    """Reject incompatible metadata and invalid numeric parameters."""
    if (
        not isinstance(payload, dict)
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != SCHEMA_VERSION
        or payload.get("model_version") != MODEL_VERSION
        or payload.get("features") != list(FEATURES)
    ):
        raise ValueError("Incompatible artifact metadata")
    params = payload.get("parameters")
    if not isinstance(params, dict) or set(params) != {"mean", "scale", "coefficients", "intercept"}:
        raise ValueError("Invalid parameter manifest")
    mean = _vector(params["mean"], "mean")
    scale = _vector(params["scale"], "scale")
    coefficients = _vector(params["coefficients"], "coefficients")
    intercept = params["intercept"]
    if type(intercept) not in (float, int) or not np.isfinite(intercept) or (scale <= 0).any():
        raise ValueError("Invalid intercept or scale")
    return NumericModel(mean, scale, coefficients, float(intercept))

def load_artifact_file(path: Path) -> NumericModel:
    """Read and validate a bounded, trusted local JSON artifact.

    The path is configured by the service operator, never supplied by an API
    request. Schema checks do not establish the authenticity of the artifact.
    """
    try:
        if not path.is_file():
            raise ValueError("Expected a regular model artifact file")
        with path.open("rb") as stream:
            raw = stream.read(MAX_ARTIFACT_BYTES + 1)
        if len(raw) > MAX_ARTIFACT_BYTES:
            raise ValueError("Model artifact exceeds the size limit")
        model = load_artifact(json.loads(raw.decode("utf-8")))
        # Extreme but finite parameters can overflow intermediate arithmetic.
        corners = np.asarray(list(product((-40., 200.), (0., 100.), (0., 100.))))
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            probs = model.predict_proba(corners)
        if not np.isfinite(probs).all():
            raise ValueError("Non-finite predictions on sensor boundary")
        return model
    except (OSError, ValueError, OverflowError, FloatingPointError, RecursionError) as exc:
        raise RuntimeError("Configured model artifact could not be loaded") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output path for generated JSON artifact")
    args = parser.parse_args()
    payload = export_artifact()
    load_artifact(payload)
    # Exclusive create prevents silently overwriting an existing artifact.
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
