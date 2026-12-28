"""
Basic data loading and cleaning functions for the Heart Disease UCI dataset.
"""

import os
import numpy as np
import pandas as pd

RAW_DATA_PATH = os.path.join("data", "raw", "heart_disease.csv")
PROCESSED_DATA_PATH = os.path.join("data", "processed", "heart_disease_clean.csv")

NUMERIC_COLUMNS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_COLUMNS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]


def load_raw_data(path=RAW_DATA_PATH):
    """Load the raw CSV file, treating '?' as missing values."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. "
            "Run 'python scripts/download_data.py' first."
        )
    df = pd.read_csv(path, na_values=["?"])
    return df


def clean_data(df):
    """
    Clean the Heart Disease dataframe:
    - Remove duplicate rows
    - Convert target to binary (0 = no disease, 1 = heart disease)
    - Convert all columns to numeric
    - Fill missing numeric values with median and categorical with mode
    """
    df = df.copy()

    # Ensure numeric types
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop exact duplicate rows if any
    before_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    dropped = before_rows - len(df)
    if dropped > 0:
        print(f"Dropped {dropped} duplicate rows.")

    # Convert multi-class target (0..4) into binary (0 = no, 1 = yes)
    df["target"] = (df["target"] > 0).astype(int)

    # Handle missing values
    for col in NUMERIC_COLUMNS:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"Filled missing values in '{col}' with median: {median_val}")

    for col in CATEGORICAL_COLUMNS:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"Filled missing values in '{col}' with mode: {mode_val}")

    # Convert discrete columns back to integers for cleanliness
    for col in CATEGORICAL_COLUMNS + ["target"]:
        df[col] = df[col].astype(int)

    return df


def save_clean_data(df, output_path=PROCESSED_DATA_PATH):
    """Save cleaned dataframe to CSV."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Cleaned dataset saved to {output_path} ({df.shape[0]} rows, {df.shape[1]} cols)")


if __name__ == "__main__":
    raw_df = load_raw_data()
    print(f"Loaded raw dataset: {raw_df.shape}")
    print("Missing values before cleaning:")
    print(raw_df.isnull().sum()[raw_df.isnull().sum() > 0])

    cleaned_df = clean_data(raw_df)
    save_clean_data(cleaned_df)
