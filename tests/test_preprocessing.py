"""Unit tests for data cleaning and preprocessing functions."""

import numpy as np
import pandas as pd

from src.data_preprocessing import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, clean_data


def _make_sample_raw_df():
    """Build a tiny synthetic raw dataframe similar to the UCI dataset."""
    return pd.DataFrame(
        [
            {
                "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
                "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
                "oldpeak": 2.3, "slope": 3, "ca": np.nan, "thal": 6, "target": 0,
            },
            {
                "age": 67, "sex": 1, "cp": 4, "trestbps": 160, "chol": 286,
                "fbs": 0, "restecg": 2, "thalach": 108, "exang": 1,
                "oldpeak": 1.5, "slope": 2, "ca": 3, "thal": np.nan, "target": 2,
            },
            {
                "age": 67, "sex": 1, "cp": 4, "trestbps": 160, "chol": 286,
                "fbs": 0, "restecg": 2, "thalach": 108, "exang": 1,
                "oldpeak": 1.5, "slope": 2, "ca": 3, "thal": np.nan, "target": 2,
            },
            {
                "age": 37, "sex": 1, "cp": 3, "trestbps": 130, "chol": 250,
                "fbs": 0, "restecg": 0, "thalach": 187, "exang": 0,
                "oldpeak": 3.5, "slope": 3, "ca": 0, "thal": 3, "target": 3,
            },
        ]
    )


def test_clean_data_removes_missing_values():
    raw = _make_sample_raw_df()
    cleaned = clean_data(raw)
    assert cleaned.isnull().sum().sum() == 0


def test_clean_data_removes_duplicates():
    raw = _make_sample_raw_df()
    cleaned = clean_data(raw)
    assert len(cleaned) == 3


def test_clean_data_binary_target():
    raw = _make_sample_raw_df()
    cleaned = clean_data(raw)
    assert set(cleaned["target"].unique()).issubset({0, 1})


def test_clean_data_preserves_expected_columns():
    raw = _make_sample_raw_df()
    cleaned = clean_data(raw)
    expected = set(NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + ["target"])
    assert set(cleaned.columns) == expected
