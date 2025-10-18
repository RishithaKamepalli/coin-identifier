#!/usr/bin/env python3
"""Simple end-to-end test for the Flask app using the test client.

It posts a single dataset image to /predict and prints the JSON response.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys

import cv2


def main():
    # Add project root to sys.path and import app to trigger model load
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from app import app, load_model  # noqa: WPS433, E402
    # Load model artifacts so we test the classifier path
    try:
        load_model()
    except Exception:
        # If load fails, the app will fallback to heuristic automatically
        pass

    # Pick a sample image (rupee_1 first available)
    dataset_root = Path("indian_coins_dataset")
    candidates = []
    for cls in ["rupee_1", "rupee_2", "rupee_5", "rupee_10"]:
        d = dataset_root / cls
        if d.exists():
            candidates.extend(list(d.glob("*.JPG")))
            candidates.extend(list(d.glob("*.jpg")))
    if not candidates:
        print("No dataset images found under indian_coins_dataset/*.")
        return
    sample = candidates[0]

    # Read and encode image as JPEG bytes
    image = cv2.imread(str(sample))
    ok, buf = cv2.imencode(".jpg", image)
    if not ok:
        print(f"Failed to encode sample image: {sample}")
        return
    image_bytes = io.BytesIO(buf.tobytes())

    with app.test_client() as client:
        data = {"image": (image_bytes, sample.name)}
        resp = client.post(
            "/predict",
            data=data,
            content_type="multipart/form-data",
        )
        print("Status:", resp.status)
        try:
            print(json.dumps(resp.get_json(), indent=2))
        except Exception:
            print(resp.data.decode("utf-8", errors="ignore"))


if __name__ == "__main__":
    main()
