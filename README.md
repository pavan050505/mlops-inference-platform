# MLOps Inference Platform

A production-oriented **portfolio demo** for serving an ML model as a validated API. The first milestone predicts simulated equipment-failure risk from temperature, vibration and pressure inputs. It is not trained on real equipment data or intended for operational safety decisions.

## Current capability

- Reproducible scikit-learn training pipeline using synthetic data and a fixed random seed
- Leakage-resistant stratified 80/20 training/holdout split with ROC-AUC and Brier evaluation against a constant-probability baseline
- FastAPI batch prediction endpoint with strict input validation and a 100-reading limit
- Model version in every prediction response, liveness and readiness endpoints
- Explicit serving mode for a locally generated and validated JSON artifact, with fail-fast startup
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

This prints a JSON report containing feature order, model version, seed, train/holdout sample counts, class prevalence, ROC-AUC (higher is better) and Brier score (lower is better). For comparison it evaluates a constant predictor using only the training-set failure prevalence. The 1,200 training rows and 300 holdout rows are disjoint; the scaler and classifier are fitted only on training rows. The demo-serving mode uses this same training procedure.

The dataset is simulated, so these scores demonstrate the evaluation pipeline, not real-world predictive validity. Do not use this model or its metrics for operational safety decisions.

## Versioned numeric model artifact

Run `python -m model_artifact model.json` to export a JSON-only model artifact. The export includes versioned feature order, scale and classifier parameters, and synthetic holdout evaluation metadata. It refuses to overwrite an existing file.

Use `load_artifact(json.loads(...))` from `model_artifact.py` to validate metadata and reconstruct numeric inference without deserializing executable pickle objects. A parity test compares the reconstructed probabilities to the original scikit-learn classifier on all 300 holdout rows. The API can serve this artifact directly without refitting the model.

## Serve an offline artifact

Generate the artifact once, then specify its path before starting the service:

```bash
python -m model_artifact model.json
MODEL_ARTIFACT_PATH=model.json uvicorn app:app --host 127.0.0.1 --port 8000
```

For PowerShell, set `$env:MODEL_ARTIFACT_PATH = 'model.json'` before running Uvicorn. Use a trusted, locally generated artifact and restrict write access to it; schema validation does not establish provenance. The configured file must be a regular JSON file no larger than 64 KiB. Its schema, features, numeric parameters, and sensor-boundary predictions are validated at startup. A missing, malformed, incompatible, or numerically unsafe artifact prevents startup instead of silently training another model. Unset the environment variable to use the original reproducible synthetic training demo.

`GET /ready` reports the model version and `model_source` (`artifact` or `synthetic_demo`). The existing batch prediction contract is unchanged. Integration tests verify that artifact-backed API probabilities match demo-mode probabilities and that configured artifacts do not trigger training.

## Run in a container

With Docker installed, build the local image:

```bash
docker build -t mlops-inference:local .
```

Run the synthetic demo with a non-root user, a read-only root filesystem and a local-only host port:

```bash
docker run --rm --name mlops-demo \
  --read-only --tmpfs /tmp --cap-drop ALL \
  --security-opt no-new-privileges \
  -p 127.0.0.1:8000:8000 mlops-inference:local
```

In a second terminal, verify readiness, liveness, batch prediction, and invalid-input rejection through HTTP:

```bash
python smoke_inference.py --expect-source synthetic_demo
```

For artifact mode, first generate a trusted artifact using the offline CLI in your local Python environment. Stop the demo before reusing port 8000. The mounted file must be readable by container UID 10001; mount only the specific artifact read-only:

```bash
python -m model_artifact model.json
docker run --rm --name mlops-artifact \
  --read-only --tmpfs /tmp --cap-drop ALL \
  --security-opt no-new-privileges \
  --mount type=bind,source="$(pwd)/model.json",target=/app/model.json,readonly \
  -e MODEL_ARTIFACT_PATH=/app/model.json \
  -p 127.0.0.1:8000:8000 mlops-inference:local
```

```bash
python smoke_inference.py --expect-source artifact
```

The Dockerfile includes a readiness health check and explicitly copies only runtime source. The build-context allowlist excludes local artifacts, secrets, tests and Git metadata. The base image uses a maintained Python 3.12 tag, not an immutable digest; direct dependencies are pinned but transitive dependency resolution is not fully locked. A real deployment would use verified image digests, a locked dependency set, vulnerability scanning, authenticated ingress, TLS and resource limits.

## Roadmap

1. ✅ Load approved versioned model artifacts into the serving API
2. ✅ Container definition and automated Python CI (container runtime verification pending)
3. Request-level metrics and drift detection
4. Load testing, monitoring and deployment documentation

Demo mode trains on synthetic data for reproducibility. Artifact mode loads an offline model; a real deployment would validate against representative data and record approval and provenance.

**Contribution transparency:** This is an AI-assisted portfolio engineering project maintained on Pavan Bhosle's GitHub. Features and tests added by his AI assistant are disclosed here; no claim is made of company employment, production use, or measured real-world model performance.
