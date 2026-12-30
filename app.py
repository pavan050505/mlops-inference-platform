"""A reproducible, synthetic equipment-failure inference demo."""
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ("temperature_c", "vibration_mm_s", "pressure_bar")
MODEL_VERSION = "equipment-risk-synthetic-v1"
SEED = 42


class SensorReading(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    temperature_c: Annotated[float, Field(ge=-40, le=200)]
    vibration_mm_s: Annotated[float, Field(ge=0, le=100)]
    pressure_bar: Annotated[float, Field(gt=0, le=100)]

    def as_row(self) -> list[float]:
        return [getattr(self, feature) for feature in FEATURES]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    readings: Annotated[list[SensorReading], Field(min_length=1, max_length=100)]


class Prediction(BaseModel):
    probability: float
    predicted_failure: bool


class PredictionResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


def train_demo_model() -> Pipeline:
    """Train deterministically on simulated readings, not actual industry data."""
    rng = np.random.default_rng(SEED)
    x = np.column_stack([
        rng.uniform(20, 115, 1500),
        rng.uniform(0, 22, 1500),
        rng.uniform(2, 12, 1500),
    ])
    logit = (x[:, 0] - 65) / 12 + (x[:, 1] - 8) / 3 + (5 - x[:, 2]) / 2
    p = 1 / (1 + np.exp(-logit))
    y = rng.binomial(1, p)
    model = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(random_state=SEED, max_iter=500)),
    ])
    return model.fit(x, y)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = train_demo_model()
    try:
        yield
    finally:
        app.state.model = None


app = FastAPI(title="MLOps Inference Platform", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, str]:
    if getattr(app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Model unavailable")
    return {"status": "ready", "model_version": MODEL_VERSION}


@app.post("/v1/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model unavailable")
    data = np.asarray([reading.as_row() for reading in request.readings])
    probabilities = model.predict_proba(data)[:, 1]
    return PredictionResponse(
        model_version=MODEL_VERSION,
        predictions=[
            Prediction(probability=float(p), predicted_failure=bool(p >= 0.5))
            for p in probabilities
        ],
    )
