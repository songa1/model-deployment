"""
Automated checks for the segmentation service.

Run after training:
    python train.py
    pytest deploy/test_inference.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))

import app as app_module  # noqa: E402

client = TestClient(app_module.app)

SAMPLE = {
    "Age": 29,
    "MonthlyIncome_RWF": 250000,
    "VisitsPerMonth": 6,
    "AvgBasket_RWF": 12000,
    "MoMoPayment_Percent": 60,
    "Distance_km": 2.5,
    "Membership_Months": 10,
}


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["k"] == 4
    assert body["n_features"] >= 5


def test_model_info_exposes_metrics() -> None:
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["metrics"]["silhouette"] <= 1.0
    assert -1.0 <= body["metrics"]["ari_vs_hierarchical"] <= 1.0
    assert len(body["cluster_profiles"]) == 4


def test_predict_returns_valid_segment() -> None:
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["segment"] <= 3
    assert body["segment_name"]
    assert body["confidence"] in {"high", "low"}
    assert body["distance_to_centroid"] >= 0


def test_missing_values_are_imputed() -> None:
    response = client.post("/predict", json={})
    assert response.status_code == 200
    assert 0 <= response.json()["segment"] <= 3


def test_out_of_range_value_is_flagged() -> None:
    extreme = dict(SAMPLE, MonthlyIncome_RWF=50_000_000)
    response = client.post("/predict", json=extreme)
    assert response.status_code == 200
    body = response.json()
    assert body["within_expected_range"] is False
    assert any("MonthlyIncome_RWF" in w for w in body["warnings"])


def test_batch_prediction() -> None:
    response = client.post("/predict/batch", json=[SAMPLE, SAMPLE])
    assert response.status_code == 200
    assert len(response.json()) == 2


def test_empty_batch_rejected() -> None:
    response = client.post("/predict/batch", json=[])
    assert response.status_code == 422


def test_negative_age_rejected() -> None:
    response = client.post("/predict", json={"Age": -5})
    assert response.status_code == 422


def test_saved_pipeline_is_usable_directly() -> None:
    model_path = Path(app_module.MODEL_DIR) / "model.joblib"
    pipe = joblib.load(model_path)
    frame = pd.DataFrame([SAMPLE])
    assert int(pipe.predict(frame)[0]) in {0, 1, 2, 3}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
