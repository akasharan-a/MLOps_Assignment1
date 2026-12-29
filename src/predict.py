"""
Simple inference helper to load the saved joblib pipeline
and make predictions on a single patient record.
"""

import os

import joblib
import pandas as pd

from src.data_preprocessing import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS

MODEL_PATH = os.path.join("models", "classifier.joblib")
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS


def load_model(model_path=MODEL_PATH):
    """Load the saved sklearn Pipeline from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run 'python -m src.train' first."
        )
    return joblib.load(model_path)


def predict_patient(model, patient_data):
    """
    Predict heart disease risk for a single patient dictionary.
    Returns a dictionary with prediction (0/1), label, and confidence score.
    """
    input_df = pd.DataFrame([patient_data])[FEATURE_COLUMNS]
    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    confidence = float(probabilities[prediction])
    disease_probability = float(probabilities[1])

    return {
        "prediction": prediction,
        "label": "Heart Disease" if prediction == 1 else "No Heart Disease",
        "confidence": round(confidence, 4),
        "disease_probability": round(disease_probability, 4),
    }


if __name__ == "__main__":
    sample_patient = {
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
    clf = load_model()
    result = predict_patient(clf, sample_patient)
    print("Sample prediction:", result)
