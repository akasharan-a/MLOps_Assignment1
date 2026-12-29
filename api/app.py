"""
FastAPI service for Heart Disease risk prediction.
Exposes /, /health, /model-info, /predict, /train, /metrics, /logs, and /dashboard.
"""

import json
import logging
import os
import time
from collections import Counter, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.data_preprocessing import clean_data, load_raw_data, save_clean_data
from src.predict import MODEL_PATH, load_model, predict_patient
from src.train import train_and_track

# Configure simple structured logging for API requests
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("heart-disease-api")

METADATA_PATH = os.path.join("models", "model_metadata.json")

# In-memory holders populated on startup
model = None
model_metadata = {}

# Simple in-memory API metrics and recent request logs
api_stats = {
    "total_requests": 0,
    "error_requests": 0,
    "total_latency_ms": 0.0,
    "requests_by_endpoint": Counter(),
    "requests_by_status": Counter(),
    "predictions_by_class": Counter(),
}
recent_logs = deque(maxlen=50)


class PatientInput(BaseModel):
    """Input schema matching the 13 clinical features of the UCI dataset."""

    age: float = Field(..., ge=1, le=120, description="Age in years")
    sex: int = Field(..., ge=0, le=1, description="1 = male, 0 = female")
    cp: int = Field(..., ge=1, le=4, description="Chest pain type (1-4)")
    trestbps: float = Field(..., ge=50, le=260, description="Resting blood pressure (mm Hg)")
    chol: float = Field(..., ge=50, le=700, description="Serum cholesterol (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl")
    restecg: int = Field(..., ge=0, le=2, description="Resting ECG results (0-2)")
    thalach: float = Field(..., ge=40, le=250, description="Maximum heart rate achieved")
    exang: int = Field(..., ge=0, le=1, description="Exercise induced angina (1/0)")
    oldpeak: float = Field(..., ge=0, le=10, description="ST depression induced by exercise")
    slope: int = Field(..., ge=1, le=3, description="Slope of peak exercise ST segment (1-3)")
    ca: int = Field(..., ge=0, le=4, description="Major vessels colored by fluoroscopy (0-3)")
    thal: int = Field(..., ge=0, le=7, description="Thalassemia (3=normal, 6=fixed, 7=reversible)")

    model_config = {
        "json_schema_extra": {
            "example": {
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
        }
    }


class PredictionResponse(BaseModel):
    """Response returned by the /predict endpoint."""

    prediction: int
    label: str
    confidence: float
    disease_probability: float


def load_artifacts():
    """Load trained model pipeline and metadata JSON."""
    global model, model_metadata
    model = load_model(MODEL_PATH)
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            model_metadata = json.load(f)
    logger.info("Loaded model from %s", MODEL_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts when the server starts."""
    load_artifacts()
    yield


app = FastAPI(
    title="Heart Disease Risk Prediction API",
    description="Predicts the risk of heart disease from patient clinical features.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log every HTTP request and update in-memory metrics and recent logs."""
    start = time.time()
    response = await call_next(request)
    duration_ms = round((time.time() - start) * 1000, 2)

    path = request.url.path
    status = response.status_code

    # Skip dashboard polling from inflating endpoint stats unnecessarily
    api_stats["total_requests"] += 1
    api_stats["total_latency_ms"] += duration_ms
    api_stats["requests_by_endpoint"][path] += 1
    api_stats["requests_by_status"][str(status)] += 1
    if status >= 400:
        api_stats["error_requests"] += 1

    recent_logs.appendleft(
        {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "method": request.method,
            "path": path,
            "status_code": status,
            "latency_ms": duration_ms,
        }
    )

    logger.info("%s %s -> %d (%.2f ms)", request.method, path, status, duration_ms)
    return response


@app.get("/")
def root():
    """Welcome endpoint listing available API routes."""
    return {
        "message": "Heart Disease Risk Prediction API",
        "docs": "/docs",
        "dashboard": "/dashboard",
        "health": "/health",
        "model_info": "/model-info",
        "predict": "/predict",
        "train": "/train",
        "metrics": "/metrics",
        "logs": "/logs",
    }


@app.get("/health")
def health_check():
    """Simple liveness/readiness check."""
    return {
        "status": "ok",
        "model_loaded": model is not None,
    }


@app.get("/model-info")
def get_model_info():
    """Return metadata and evaluation metrics for the deployed model."""
    if not model_metadata:
        raise HTTPException(status_code=404, detail="Model metadata not found.")
    return model_metadata


@app.get("/metrics")
def get_metrics():
    """Return live in-memory API metrics as JSON."""
    total = api_stats["total_requests"]
    avg_latency = round(api_stats["total_latency_ms"] / total, 2) if total > 0 else 0.0
    return {
        "total_requests": total,
        "error_requests": api_stats["error_requests"],
        "average_latency_ms": avg_latency,
        "total_predictions": sum(api_stats["predictions_by_class"].values()),
        "predictions_by_class": dict(api_stats["predictions_by_class"]),
        "requests_by_endpoint": dict(api_stats["requests_by_endpoint"]),
        "requests_by_status": dict(api_stats["requests_by_status"]),
    }


@app.get("/logs")
def get_logs():
    """Return the most recent API request logs."""
    return {"count": len(recent_logs), "logs": list(recent_logs)}


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    """Serve a lightweight HTML dashboard displaying live API metrics and request logs."""
    metrics = get_metrics()

    endpoint_rows = "".join(
        f"<tr><td>{ep}</td><td>{cnt}</td></tr>"
        for ep, cnt in sorted(metrics["requests_by_endpoint"].items())
    ) or "<tr><td colspan='2'>No requests yet</td></tr>"

    log_rows = "".join(
        f"<tr>"
        f"<td>{entry['timestamp']}</td>"
        f"<td>{entry['method']}</td>"
        f"<td>{entry['path']}</td>"
        f"<td>{entry['status_code']}</td>"
        f"<td>{entry['latency_ms']} ms</td>"
        f"</tr>"
        for entry in list(recent_logs)[:20]
    ) or "<tr><td colspan='5'>No logs yet</td></tr>"

    pred_0 = metrics["predictions_by_class"].get("0", 0)
    pred_1 = metrics["predictions_by_class"].get("1", 0)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta http-equiv="refresh" content="5">
  <title>API Metrics & Logs Dashboard</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #1e222a; color: #e5e9f0; }}
    h1 {{ margin-bottom: 4px; }}
    .sub {{ color: #9aa5b1; margin-top: 0; font-size: 14px; }}
    .cards {{ display: flex; gap: 16px; flex-wrap: wrap; margin: 20px 0; }}
    .card {{ background: #2b303b; padding: 16px 20px; border-radius: 8px; min-width: 160px; }}
    .card .label {{ font-size: 12px; color: #9aa5b1; text-transform: uppercase; }}
    .card .val {{ font-size: 26px; font-weight: bold; margin-top: 6px; }}
    table {{ width: 100%; border-collapse: collapse; background: #2b303b; margin-top: 10px; }}
    th, td {{
      padding: 8px 12px;
      border-bottom: 1px solid #3c4250;
      text-align: left;
      font-size: 14px;
    }}
    th {{ background: #343a46; }}
    h2 {{ margin-top: 28px; }}
  </style>
</head>
<body>
  <h1>Heart Disease API — Metrics &amp; Logs Dashboard</h1>
  <p class="sub">Auto-refreshes every 5 seconds | JSON endpoints: /metrics &amp; /logs</p>

  <div class="cards">
    <div class="card">
      <div class="label">Total Requests</div>
      <div class="val">{metrics['total_requests']}</div>
    </div>
    <div class="card">
      <div class="label">Avg Latency</div>
      <div class="val">{metrics['average_latency_ms']} ms</div>
    </div>
    <div class="card">
      <div class="label">Error Requests</div>
      <div class="val">{metrics['error_requests']}</div>
    </div>
    <div class="card">
      <div class="label">Predictions (0 / 1)</div>
      <div class="val">{pred_0} / {pred_1}</div>
    </div>
  </div>

  <h2>Requests by Endpoint</h2>
  <table>
    <thead><tr><th>Endpoint</th><th>Count</th></tr></thead>
    <tbody>{endpoint_rows}</tbody>
  </table>

  <h2>Recent Request Logs (latest 20)</h2>
  <table>
    <thead><tr><th>Timestamp</th><th>Method</th><th>Path</th><th>Status</th><th>Latency</th></tr></thead>
    <tbody>{log_rows}</tbody>
  </table>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientInput):
    """Predict heart disease risk for a single patient record."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    result = predict_patient(model, patient.model_dump())
    api_stats["predictions_by_class"][str(result["prediction"])] += 1
    logger.info(
        "Prediction=%d (confidence=%.4f)",
        result["prediction"],
        result["confidence"],
    )
    return result


@app.post("/train")
def retrain_model():
    """Run data preprocessing, retrain models with MLflow, and reload the best model."""
    try:
        logger.info("Starting data preprocessing and retraining pipeline...")
        raw_df = load_raw_data()
        cleaned_df = clean_data(raw_df)
        save_clean_data(cleaned_df)

        train_and_track()
        load_artifacts()

        return {
            "status": "trained",
            "best_model": model_metadata.get("best_model"),
            "metrics": model_metadata.get("metrics"),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Training pipeline failed")
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}") from exc
