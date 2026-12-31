# MLOps Inference Platform

A production-oriented **portfolio demo** for serving an ML model as a validated API. The first milestone predicts simulated equipment-failure risk from temperature, vibration and pressure inputs. It is not trained on real equipment data or intended for operational safety decisions.

## Current capability

- Reproducible scikit-learn training pipeline using synthetic data and a fixed random seed
- Leakage-resistant stratified 80/20 training/holdout split with ROC-AUC and Brier evaluation against a constant-probability baseline
- FastAPI batch prediction endpoint with strict input validation and a 100-reading limit
- Model version in every response, liveness and readiness endpoints
- Automated tests for schema rejection, batch limits, prediction ordering and training reproducibility

## Run locally

Requires Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
uvicorn app:app --host 127.0.0.1 --port 8000
```

On Windows, activate using `.venv\Scripts\activate`.

Open `http://127.0.0.1:8000/docs` or send:

```bash
curl -X POST http://127.0.0.1:8000/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{"readings":[{"temperature_c":90,"vibration_mm_s":12,"pressure_bar":5}]}'
```

## Offline model evaluation

```bash
python -m training
```

This prints a JSON report containing feature order, model version, seed, train/holdout sample counts, class prevalence, ROC-AUC (higher is better) and Brier score (lower is better). For comparison it evaluates a constant predictor using only the training-set failure prevalence. The 1,200 training rows and 300 holdout rows are disjoint; the scaler and classifier are fitted only on training rows. The API uses this same training procedure.

The dataset is simulated, so these scores demonstrate the evaluation pipeline, not real-world predictive validity. Do not use this model or its metrics for operational safety decisions.

## Versioned numeric model artifact

Run `python -m model_artifact model.json` to export a JSON-only model artifact. The export includes versioned feature order, scale and classifier parameters, and synthetic holdout evaluation metadata. It refuses to overwrite an existing file.

Use `load_artifact(json.loads(...))` from `model_artifact.py` to validate metadata and reconstruct numeric inference without deserializing executable pickle objects. A parity test compares the reconstructed probabilities to the original scikit-learn classifier on all 300 holdout rows. This is an offline demonstration; the HTTP API still trains the demo model at startup until artifact serving is introduced. Only load trusted locally generated artifacts; schema validation does not establish provenance.

## Roadmap

1. Load approved versioned model artifacts into the serving API
2. Docker image and automated CI
3. Request-level metrics and drift detection
4. Load testing, monitoring and deployment documentation

The model currently trains at startup on synthetic data for easy reproducibility. A real deployment would train offline, validate against representative data, and load an approved model artifact.

**Contribution transparency:** This is an AI-assisted portfolio engineering project maintained on Pavan Bhosle's GitHub. Features and tests added by his AI assistant are disclosed here; no claim is made of company employment, production use, or measured real-world model performance.
