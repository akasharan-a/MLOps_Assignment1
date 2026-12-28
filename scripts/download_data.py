"""
Script to download the Heart Disease UCI (Cleveland) dataset
and save it as a CSV file inside data/raw/.
"""

import os
import urllib.request

# Direct URL from UCI Machine Learning Repository (Cleveland dataset)
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

# Column names from the UCI Heart Disease documentation
COLUMNS = [
    "age",       # Age in years
    "sex",       # 1 = male, 0 = female
    "cp",        # Chest pain type (1-4)
    "trestbps",  # Resting blood pressure (mm Hg)
    "chol",      # Serum cholesterol (mg/dl)
    "fbs",       # Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)
    "restecg",   # Resting ECG results (0-2)
    "thalach",   # Maximum heart rate achieved
    "exang",     # Exercise induced angina (1 = yes, 0 = no)
    "oldpeak",   # ST depression induced by exercise
    "slope",     # Slope of the peak exercise ST segment (1-3)
    "ca",        # Number of major vessels colored by fluoroscopy (0-3)
    "thal",      # Thalassemia (3 = normal, 6 = fixed defect, 7 = reversible)
    "target",    # Diagnosis of heart disease (0 = absent, 1-4 = present)
]

RAW_DATA_DIR = os.path.join("data", "raw")
RAW_DATA_PATH = os.path.join(RAW_DATA_DIR, "heart_disease.csv")


def download_dataset(url=DATA_URL, output_path=RAW_DATA_PATH):
    """Download the raw dataset and save it with proper column headers."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"Downloading dataset from: {url}")
    response = urllib.request.urlopen(url, timeout=30)
    raw_text = response.read().decode("utf-8").strip()

    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

    # Save with header row so pandas can read it directly
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(",".join(COLUMNS) + "\n")
        for line in lines:
            f.write(line + "\n")

    print(f"Saved {len(lines)} rows to {output_path}")


if __name__ == "__main__":
    download_dataset()
