"""
FastAPI service for Heart Disease risk prediction.
Exposes /health, /model-info, /predict, and /train endpoints.
"""

import json
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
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
    description="Classify the risk of heart disease from clinical features.",
    version="0.0.1",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log every incoming HTTP request with status code and latency."""
    start = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - start) * 1000
    logger.info(
        "%s %s -> %d (%.2f ms)",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


@app.get("/")
def root():
    """Welcome endpoint listing available API routes."""
    return {
        "message": "Heart Disease Risk Prediction API",
        "docs": "/docs",
        "health": "/health",
        "model_info": "/model-info",
        "predict": "/predict",
        "train": "/train",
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


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientInput):
    """Predict heart disease risk for a single patient record."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    result = predict_patient(model, patient.model_dump())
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
