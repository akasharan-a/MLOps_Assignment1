# Heart Disease Risk Prediction — End-to-End MLOps Report

- **Course**: Machine Learning Operations (MLOps) — Experimental Learning Assignment
- **Dataset**: Heart Disease UCI Dataset (Cleveland, 303 records, 14 columns)
- **Repository**: `<ADD_YOUR_GITHUB_REPOSITORY_URL_HERE>`

---

## 1. Project Overview

The goal of this project is to build, track, test, containerize, deploy, and monitor a reproducible binary classifier that predicts the presence of heart disease from patient clinical data.

## 2. System Architecture

```mermaid
flowchart LR
    A["UCI Heart Disease Dataset"] --> B["scripts/download_data.py"]
    B --> C["src/data_preprocessing.py"]
    C --> D["src/eda.py & notebooks/eda.ipynb"]
    C --> E["src/train.py (sklearn Pipeline + RandomizedSearchCV)"]
    E --> F["MLflow Tracking (mlruns/)"]
    E --> G["models/classifier.joblib"]
    G --> H["FastAPI Service (port 8200)"]
    H --> I["Docker Image"]
    I --> J["Kubernetes (mlops-assignment-1)"]
    H --> K["Built-in Metrics & Logs (/metrics, /logs, /dashboard)"]
```

## 3. Setup & Installation

```bash
pip install -r requirements.txt
pip install ruff pytest httpx
python scripts/download_data.py
python -m src.eda
python -m src.train
pytest -v
```

## 4. Exploratory Data Analysis (EDA)

- **Raw shape**: 303 rows × 14 columns (13 clinical features + 1 target)
- **Missing values**: `ca` (4 missing), `thal` (2 missing) — imputed with column mode (`0` and `3`).
- **Duplicates**: None found.
- **Target encoding**: Original target `0..4` converted to binary (`0` = No Disease, `1` = Heart Disease).
- **Class balance**: 164 negative (`0`) vs 139 positive (`1`) — reasonably balanced.

Plots saved in `reports/figures/` (using Seaborn `darkgrid`):
- `missing_values.png`
- `class_balance.png`
- `feature_histograms.png`
- `correlation_heatmap.png`
- `feature_relationships.png`

## 5. Feature Engineering & Model Development

A reusable `sklearn` `ColumnTransformer` + `Pipeline` was built in `src/train.py`:
- **Numeric features** (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`): `SimpleImputer(strategy="median")` + `StandardScaler()`
- **Categorical features** (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`

Two classifiers were tuned with **RandomizedSearchCV** using **5-fold stratified cross-validation** on an 80/20 stratified train/test split (242 train / 61 test):

| Model | Best Hyperparameters | CV ROC-AUC | Test Accuracy | Precision | Recall | F1-Score | Test ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** (Selected) | `solver='lbfgs'`, `alpha=0.2069` | 0.9029 | 0.8689 | 0.8333 | 0.8929 | 0.8621 | **0.9632** |
| Random Forest | `n_estimators=50`, `max_depth=7`, `min_samples_split=10`, `min_samples_leaf=4` | 0.9054 | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9502 |

**Selection rationale**: Both models achieved identical test accuracy (`0.8689`), while Logistic Regression achieved the higher test ROC-AUC (`0.9632` vs `0.9502`) and offers simpler interpretability for clinical data.

## 6. Experiment Tracking (MLflow)

Local file-based MLflow tracking (`mlruns/`, experiment `heart-disease-classification`) logs for every run:
- Parameters: model name, CV folds, tuning method, best hyperparameters
- Metrics: `cv_roc_auc`, `accuracy`, `precision`, `recall`, `f1_score`, `roc_auc`
- Artifacts: confusion matrix plot, ROC curve plot, and serialized `sklearn` model pipeline

> **Screenshot placeholder**: Add MLflow UI screenshot to `screenshots/mlflow_ui.png`

## 7. Model Packaging & Reproducibility

- Full preprocessing + model pipeline saved to `models/classifier.joblib` via `joblib`.
- Model metadata and evaluation metrics saved to `models/model_metadata.json`.
- Clean pinned dependencies stored in `requirements.txt`.
- Reusable inference helper in `src/predict.py` and notebooks in `notebooks/`.

## 8. CI/CD Pipeline & Automated Testing

- **Linting**: Ruff (`pyproject.toml`, rules `E`, `F`, `I`).
- **Testing**: 15 Pytest tests covering data cleaning, model pipeline, and all FastAPI endpoints (`/`, `/health`, `/model-info`, `/predict`, `/train`, `/metrics`, `/logs`, `/dashboard`).
- **GitHub Actions** (`.github/workflows/ci.yml`): runs on push/PR to `main` → install dependencies → `ruff check` → download data if missing → `python -m src.train` → `pytest -v` → upload `models/` and `reports/figures/` as artifacts.

> **Screenshot placeholder**: Add GitHub Actions workflow run screenshot to `screenshots/ci_cd_pass.png`

## 9. Containerization & Kubernetes Deployment

- **FastAPI** (`api/app.py`) serves on port `8200` with Pydantic input validation and request logging.
- **Docker**: `Dockerfile` builds a lightweight `python:3.13-slim` image.
- **Kubernetes**:
  - `k8s/deployment.yaml`: Deployment `mlops-assignment-1` with 2 replicas, CPU/memory limits, and `/health` readiness/liveness probes on port `8200`.
  - `k8s/service.yaml`: `LoadBalancer` service `mlops-assignment-1-service` mapping port `80` → `8200`.
  - `scripts/deploy_k8s.sh`: helper script to build, load into Minikube, apply manifests, and print status.

> **Screenshot placeholders**: Add `screenshots/docker_predict.png` and `screenshots/k8s_deployment.png`

## 10. Monitoring & Logging

- Structured request logging middleware records timestamp, HTTP method, path, status code, and latency for every call.
- In-memory metrics exposed at `GET /metrics` (total requests, error count, average latency, predictions by class, requests by endpoint and status code).
- Recent request logs exposed at `GET /logs` (latest 50 entries).
- Built-in auto-refreshing HTML dashboard served at `GET /dashboard` (refreshes every 5 seconds).

> **Screenshot placeholder**: Add dashboard screenshot to `screenshots/api_dashboard.png`
