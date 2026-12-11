import numpy as np
from fastapi.testclient import TestClient
from src.api import app
from src.stage4_drift import calculate_psi, simulate_concept_and_data_drift

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_predict_valid_payload():
    payload = {"features": [0.1] * 30}
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert isinstance(body["is_fraud"], bool)


def test_predict_wrong_feature_length():
    res = client.post("/predict", json={"features": [0.1] * 10})
    assert res.status_code == 422


def test_predict_nan_rejected():
    bad = [0.1] * 29 + [float("nan")]
    res = client.post("/predict", json={"features": bad})
    assert res.status_code == 422


def test_psi_identical_distributions():
    rng = np.random.default_rng(42)
    ref = rng.uniform(0, 1, 1000)
    assert calculate_psi(ref, ref) < 1e-4


def test_drift_simulation_triggers_alert():
    rng = np.random.default_rng(42)
    X_ref = rng.normal(0, 1, (500, 30))
    scores_ref = rng.uniform(0, 0.2, 500)
    report = simulate_concept_and_data_drift(X_ref, scores_ref)
    assert report["drift_alert"] is True