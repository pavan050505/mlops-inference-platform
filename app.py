"""A reproducible, synthetic equipment-failure inference demo."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from model_artifact import load_artifact_file
from training import FEATURES, MODEL_VERSION, train_demo_model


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


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.model_source = None
    artifact_path = os.environ.get("MODEL_ARTIFACT_PATH")
    if artifact_path is None:
        model = train_demo_model()
        source = "synthetic_demo"
    else:
        # Operator-controlled local path only. Never fall back to training
        # when an explicitly configured artifact is missing or invalid.
        model = load_artifact_file(Path(artifact_path))
        source = "artifact"
    app.state.model = model
    app.state.model_source = source
    try:
        yield
    finally:
        app.state.model = None
        app.state.model_source = None


app = FastAPI(title="MLOps Inference Platform", version="0.3.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, str]:
    if getattr(app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Model unavailable")
    return {
        "status": "ready",
        "model_version": MODEL_VERSION,
        "model_source": app.state.model_source,
    }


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
