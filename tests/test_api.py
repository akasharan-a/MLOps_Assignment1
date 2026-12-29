"""Integration tests for the FastAPI serving endpoints."""

import pytest
from fastapi.testclient import TestClient

from api.app import app

SAMPLE_PATIENT = {
    "age": 63,
    "sex": 1,
    "cp": 1,
    "trestbps": 145,
    "chol": 233,
    "fbs": 1,
    "restecg": 2,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 2.3,
    "slope": 3,
    "ca": 0,
    "thal": 6,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["docs"] == "/docs"


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info_endpoint(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert "best_model" in body
    assert "metrics" in body


def test_predict_endpoint_valid_input(client):
    response = client.post("/predict", json=SAMPLE_PATIENT)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["confidence"] <= 1.0
    assert 0.0 <= body["disease_probability"] <= 1.0


def test_predict_endpoint_invalid_input(client):
    bad_payload = dict(SAMPLE_PATIENT)
    bad_payload["age"] = 999  # exceeds max validation bound
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_metrics_endpoint(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert "total_requests" in body
    assert "average_latency_ms" in body
    assert "requests_by_endpoint" in body


def test_logs_endpoint(client):
    response = client.get("/logs")
    assert response.status_code == 200
    body = response.json()
    assert "logs" in body
    assert body["count"] >= 1


def test_dashboard_endpoint(client):
    response = client.get("/dashboard")
    assert response.status_code == 200
    assert "Metrics &amp; Logs Dashboard" in response.text


def test_mlflow_endpoint_returns_503_when_backend_down(client):
    response = client.get("/mlflow")
    assert response.status_code == 503
    assert "MLflow UI backend is not running" in response.json()["detail"]


def test_train_endpoint_triggers_pipeline(client, monkeypatch):
    import api.app as app_module

    called = {"prep": False, "train": False, "reload": False}

    monkeypatch.setattr(app_module, "load_raw_data", lambda: None)
    monkeypatch.setattr(app_module, "clean_data", lambda df: df)

    def fake_save(_df):
        called["prep"] = True

    def fake_train():
        called["train"] = True

    def fake_reload():
        called["reload"] = True

    monkeypatch.setattr(app_module, "save_clean_data", fake_save)
    monkeypatch.setattr(app_module, "train_and_track", fake_train)
    monkeypatch.setattr(app_module, "load_artifacts", fake_reload)

    response = client.post("/train")
    assert response.status_code == 200
    assert response.json()["status"] == "trained"
    assert all(called.values())
