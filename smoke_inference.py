"""Check a running inference server through its public HTTP contract."""

import argparse
import json
import math
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request_json(base_url, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        base_url.rstrip("/") + path,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=3) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        with exc:
            return exc.code, json.load(exc)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def smoke(base_url, expected_source, timeout=45):
    deadline = time.monotonic() + timeout
    while True:
        try:
            status, ready = request_json(base_url, "/ready")
            if status == 200:
                break
        except (OSError, URLError):
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError("Server did not become ready before timeout")
        time.sleep(0.5)

    check(ready.get("status") == "ready", "Readiness response is invalid")
    check(ready.get("model_source") == expected_source, "Unexpected serving mode")
    version = ready.get("model_version")
    check(isinstance(version, str) and bool(version), "Missing model version")

    status, health = request_json(base_url, "/health")
    check(status == 200 and health == {"status": "ok"}, "Liveness failed")

    payload = {
        "readings": [
            {"temperature_c": 25, "vibration_mm_s": 1, "pressure_bar": 2},
            {"temperature_c": 120, "vibration_mm_s": 25, "pressure_bar": 20},
        ]
    }
    status, result = request_json(base_url, "/v1/predict", payload)
    check(status == 200 and result.get("model_version") == version, "Prediction failed")
    predictions = result.get("predictions", [])
    check(len(predictions) == 2, "Unexpected prediction count")
    for prediction in predictions:
        probability = prediction.get("probability")
        check(
            type(probability) in (int, float) and math.isfinite(probability)
            and 0 <= probability <= 1,
            "Invalid probability",
        )
        check(
            prediction.get("predicted_failure") is (probability >= 0.5),
            "Prediction threshold does not match probability",
        )
    status, _ = request_json(base_url, "/v1/predict", {"readings": []})
    check(status == 422, "Empty batch was not rejected")
    print(f"Smoke checks passed: {expected_source}, {version}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--expect-source", choices=("synthetic_demo", "artifact"), required=True)
    parser.add_argument("--timeout", type=float, default=45)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    smoke(args.url, args.expect_source, args.timeout)


if __name__ == "__main__":
    main()
