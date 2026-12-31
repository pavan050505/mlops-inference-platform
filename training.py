"""Deterministic training and holdout evaluation for the synthetic demo."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ("temperature_c", "vibration_mm_s", "pressure_bar")
MODEL_VERSION = "equipment-risk-synthetic-v2"
SEED = 42
SAMPLE_COUNT = 1500
HOLDOUT_FRACTION = 0.2


def generate_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Simulate equipment readings and failure labels (not industry data)."""
    rng = np.random.default_rng(SEED)
    x = np.column_stack([
        rng.uniform(20, 115, SAMPLE_COUNT),
        rng.uniform(0, 22, SAMPLE_COUNT),
        rng.uniform(2, 12, SAMPLE_COUNT),
    ])
    logit = (x[:, 0] - 65) / 12 + (x[:, 1] - 8) / 3 + (5 - x[:, 2]) / 2
    p = 1 / (1 + np.exp(-logit))
    return x, rng.binomial(1, p)


def split_indices(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reserve holdout before fitting any preprocessing or classifier."""
    train, holdout = train_test_split(
        np.arange(len(y)), test_size=HOLDOUT_FRACTION,
        random_state=SEED, stratify=y,
    )
    return train, holdout


def train_demo_model() -> Pipeline:
    """Return the versioned model fitted exclusively on the training split."""
    x, y = generate_dataset()
    train, _ = split_indices(y)
    model = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(random_state=SEED, max_iter=500)),
    ])
    return model.fit(x[train], y[train])


def evaluate_model() -> dict:
    """Evaluate the same training procedure used by the API on unseen rows."""
    x, y = generate_dataset()
    train, holdout = split_indices(y)
    model = train_demo_model()
    probabilities = model.predict_proba(x[holdout])[:, 1]
    # Estimate the constant-probability baseline from training labels only.
    prevalence = float(y[train].mean())
    baseline = np.full(len(holdout), prevalence)
    return {
        "dataset_kind": "synthetic",
        "model_version": MODEL_VERSION,
        "seed": SEED,
        "features": list(FEATURES),
        "samples": {"total": len(y), "training": len(train), "holdout": len(holdout)},
        "prevalence": {"training": prevalence, "holdout": float(y[holdout].mean())},
        "metrics": {
            "roc_auc": float(roc_auc_score(y[holdout], probabilities)),
            "brier_score": float(brier_score_loss(y[holdout], probabilities)),
        },
        "constant_baseline": {
            "probability": prevalence,
            "roc_auc": float(roc_auc_score(y[holdout], baseline)),
            "brier_score": float(brier_score_loss(y[holdout], baseline)),
        },
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_model(), indent=2, allow_nan=False))
