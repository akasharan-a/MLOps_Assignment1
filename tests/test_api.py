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
