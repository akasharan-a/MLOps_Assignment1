# Heart Disease Risk Prediction — MLOps Assignment 1

End-to-end machine learning project using the **Heart Disease UCI (Cleveland)** dataset, covering data acquisition, EDA, model training and tuning, MLflow experiment tracking, FastAPI serving, automated testing & CI/CD (GitHub Actions + Ruff + Pytest), Docker containerization, Kubernetes deployment, and a built-in API metrics/logs dashboard.

## Project Structure

```text
.
├── .github/workflows/ci.yml      # GitHub Actions CI/CD (lint, train, test, upload artifacts)
├── api/app.py                    # FastAPI server (/, /health, /model-info, /predict, /train, /metrics, /logs, /dashboard)
├── data/
│   ├── raw/heart_disease.csv     # Downloaded UCI dataset (303 rows, 14 cols)
│   └── processed/heart_disease_clean.csv
├── k8s/
│   ├── deployment.yaml           # Kubernetes Deployment (mlops-assignment-1, port 8200)
│   └── service.yaml              # Kubernetes LoadBalancer Service (80 -> 8200)
├── models/
│   ├── classifier.joblib         # Saved sklearn Pipeline (preprocessing + best model)
│   └── model_metadata.json       # Metrics, best params, feature list
├── notebooks/
│   ├── eda.ipynb                 # Exploratory Data Analysis notebook
│   ├── training.ipynb            # Training & evaluation notebook (uses src/train.py)
│   └── inference.ipynb           # Sample inference notebook (uses src/predict.py)
├── reports/
│   ├── figures/                  # EDA, confusion matrix, and ROC curve plots
│   └── final_report.md           # Written assignment report draft
├── screenshots/                  # Place MLflow, CI/CD, K8s, and Grafana screenshots here
├── scripts/
│   ├── download_data.py          # Downloads UCI Cleveland dataset
│   └── deploy_k8s.sh             # Builds image and deploys to local Kubernetes
├── src/
│   ├── data_preprocessing.py     # Cleaning and imputation helpers
│   ├── eda.py                    # Script to generate EDA plots (sns darkgrid)
│   ├── train.py                  # Pipeline, RandomizedSearchCV, MLflow logging
│   └── predict.py                # Reusable inference helper
├── tests/                        # Pytest unit and API integration tests
├── Dockerfile
├── pyproject.toml                # Ruff linter configuration
└── requirements.txt
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install ruff pytest httpx
```

## Step-by-Step Usage

### 1. Download Data & Run EDA
```bash
python scripts/download_data.py
python -m src.eda
```
Plots are saved to `reports/figures/` using Seaborn `darkgrid`.

### 2. Train Models & Track Experiments with MLflow
```bash
python -m src.train
```
To view logged experiments locally:
```bash
mlflow ui --backend-store-uri file:./mlruns
```

### 3. Run Sample Inference
```bash
python -m src.predict
```

### 4. Lint & Run Tests
```bash
ruff check src api tests scripts
pytest -v
```

### 5. Run the FastAPI Server
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8200
```
Endpoints:
- `GET /` — welcome JSON listing all routes
- `GET /docs` — Swagger UI
- `GET /health` — health/readiness check
- `GET /model-info` — deployed model name & metrics
- `POST /predict` — predict heart disease risk & confidence
- `POST /train` — run data cleaning, retrain with MLflow, and reload the model
- `GET /metrics` — live JSON API metrics
- `GET /logs` — recent request logs (JSON)
- `GET /dashboard` — auto-refreshing HTML metrics & logs dashboard

Sample prediction request:
```bash
curl -X POST http://localhost:8200/predict \
  -H "Content-Type: application/json" \
  -d '{"age":63,"sex":1,"cp":1,"trestbps":145,"chol":233,"fbs":1,"restecg":2,"thalach":150,"exang":0,"oldpeak":2.3,"slope":3,"ca":0,"thal":6}'
```

### 6. Build & Run with Docker
```bash
docker build -t heart-disease-api:latest .
docker run -p 8200:8200 heart-disease-api:latest
```
Then open:
- Swagger UI: `http://localhost:8200/docs`
- Metrics & Logs Dashboard: `http://localhost:8200/dashboard`

### 7. Deploy to Local Kubernetes (Minikube / Docker Desktop)
```bash
bash scripts/deploy_k8s.sh
```
Or manually:
```bash
docker build -t heart-disease-api:latest .
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl get pods -l app=mlops-assignment-1
kubectl get svc mlops-assignment-1-service
```
