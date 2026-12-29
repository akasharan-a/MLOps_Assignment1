"""Unit tests for model pipeline building, evaluation, and inference."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_preprocessing import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS
from src.predict import predict_patient
from src.train import build_preprocessor, evaluate_model


def _make_tiny_dataset():
    rng = np.random.default_rng(42)
    n = 20
    data = {
        "age": rng.integers(30, 75, size=n),
        "trestbps": rng.integers(100, 170, size=n),
        "chol": rng.integers(150, 320, size=n),
        "thalach": rng.integers(90, 190, size=n),
        "oldpeak": rng.uniform(0.0, 4.0, size=n),
        "sex": rng.integers(0, 2, size=n),
        "cp": rng.integers(1, 5, size=n),
        "fbs": rng.integers(0, 2, size=n),
        "restecg": rng.integers(0, 3, size=n),
        "exang": rng.integers(0, 2, size=n),
        "slope": rng.integers(1, 4, size=n),
        "ca": rng.integers(0, 4, size=n),
        "thal": rng.choice([3, 6, 7], size=n),
    }
    X = pd.DataFrame(data)[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS]
    y = pd.Series(rng.integers(0, 2, size=n))
    return X, y


def test_preprocessor_and_pipeline_fit_predict():
    X, y = _make_tiny_dataset()
    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=500)),
        ]
    )
    pipe.fit(X, y)
    metrics, y_pred, y_prob = evaluate_model(pipe, X, y)

    assert len(y_pred) == len(y)
    assert len(y_prob) == len(y)
    for key in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
        assert 0.0 <= metrics[key] <= 1.0


def test_predict_patient_output_format():
    X, y = _make_tiny_dataset()
    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=500)),
        ]
    )
    pipe.fit(X, y)

    sample = X.iloc[0].to_dict()
    result = predict_patient(pipe, sample)

    assert result["prediction"] in (0, 1)
    assert result["label"] in ("Heart Disease", "No Heart Disease")
    assert 0.0 <= result["confidence"] <= 1.0
    assert 0.0 <= result["disease_probability"] <= 1.0
