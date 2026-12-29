"""
Feature engineering, model training, hyperparameter tuning,
and MLflow experiment tracking for the Heart Disease UCI classifier.
"""

import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_preprocessing import (
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    PROCESSED_DATA_PATH,
    clean_data,
    load_raw_data,
    save_clean_data,
)

RANDOM_STATE = 100
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "classifier.joblib")
METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")
FIGURES_DIR = os.path.join("reports", "figures")
EXPERIMENT_NAME = "heart-disease-classification"


def build_preprocessor():
    """Create a ColumnTransformer for numeric scaling and categorical encoding."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_COLUMNS),
            ("cat", categorical_transformer, CATEGORICAL_COLUMNS),
        ]
    )
    return preprocessor


def load_training_data():
    """Load the cleaned dataset, generating it if it does not exist yet."""
    if not os.path.exists(PROCESSED_DATA_PATH):
        raw_df = load_raw_data()
        df = clean_data(raw_df)
        save_clean_data(df)
    else:
        df = pd.read_csv(PROCESSED_DATA_PATH)
    return df


def evaluate_model(model, X_test, y_test):
    """Compute standard binary classification metrics on the test set."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
        "precision": round(float(precision_score(y_test, y_pred)),3),
        "recall": round(float(recall_score(y_test, y_pred)), 3),
        "f1_score": round(float(f1_score(y_test, y_pred)), 3),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 3),
    }
    return metrics, y_pred, y_prob


def save_evaluation_plots(model_name, y_test, y_pred, y_prob, output_dir=FIGURES_DIR):
    """Save confusion matrix and ROC curve plots for a trained model."""
    os.makedirs(output_dir, exist_ok=True)
    sns.set_style("darkgrid")
    safe_name = model_name.lower().replace(" ", "_")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["No Disease", "Disease"]
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_name}")
    cm_path = os.path.join(output_dir, f"confusion_matrix_{safe_name}.png")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    # ROC Curve
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax, name=model_name)
    ax.plot([0, 1], [0, 1], "k--", label="Random Guess")
    ax.set_title(f"ROC Curve - {model_name}")
    ax.legend(loc="lower right")
    roc_path = os.path.join(output_dir, f"roc_curve_{safe_name}.png")
    fig.tight_layout()
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)

    return cm_path, roc_path


def get_model_configs():
    """Return candidate models and their hyperparameter search spaces."""
    return [
        {
            "name": "Logistic Regression",
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "param_dist": {
                "classifier__alpha": np.logspace(-2, 3, 20),
                "classifier__solver": ["lbfgs"],
            },
            "n_iter": 12,
        },
        {
            "name": "Random Forest",
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE),
            "param_dist": {
                "classifier__n_estimators": [50, 100, 150, 200, 300],
                "classifier__max_depth": [None, 3, 5, 7, 10],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
            },
            "n_iter": 15,
        },
    ]


def train_and_track():
    """Train all candidate models, track runs with MLflow, and save the best model."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Set up local file-based MLflow tracking (mlruns/ folder)
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_training_data()
    feature_cols = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
    X = df[feature_cols]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {X_train.shape[0]} rows | Test size: {X_test.shape[0]} rows")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    best_model = None
    best_model_name = None
    best_roc_auc = -1.0
    best_metrics = {}
    best_params = {}
    results_summary = []

    for config in get_model_configs():
        name = config["name"]
        print(f"\n--- Training & tuning: {name} ---")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", config["estimator"]),
            ]
        )

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=config["param_dist"],
            n_iter=config["n_iter"],
            scoring="roc_auc",
            cv=cv,
            random_state=42,
            n_jobs=-1,
        )

        with mlflow.start_run(run_name=name):
            search.fit(X_train, y_train)
            tuned_model = search.best_estimator_

            metrics, y_pred, y_prob = evaluate_model(tuned_model, X_test, y_test)
            metrics["cv_roc_auc"] = float(search.best_score_)

            # Log hyperparameters and metrics
            mlflow.log_param("model_name", name)
            mlflow.log_param("cv_folds", 5)
            mlflow.log_param("tuning_method", "RandomizedSearchCV")
            for k, v in search.best_params_.items():
                mlflow.log_param(k, v)

            for k, v in metrics.items():
                mlflow.log_metric(k, round(v, 4))

            # Save and log evaluation plots
            cm_path, roc_path = save_evaluation_plots(name, y_test, y_pred, y_prob)
            mlflow.log_artifact(cm_path, artifact_path="plots")
            mlflow.log_artifact(roc_path, artifact_path="plots")

            # Log trained pipeline artifact
            mlflow.sklearn.log_model(
                tuned_model,
                name="model",
                skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
            )

            print(f"Best params: {search.best_params_}")
            print(
                f"CV ROC-AUC: {metrics['cv_roc_auc']:.3f} | "
                f"Test Acc: {metrics['accuracy']:.3f} | "
                f"Prec: {metrics['precision']:.3f} | "
                f"Rec: {metrics['recall']:.3f} | "
                f"F1: {metrics['f1_score']:.3f} | "
                f"ROC-AUC: {metrics['roc_auc']:.3f}"
            )

            results_summary.append({"model": name, **metrics})

            if metrics["roc_auc"] > best_roc_auc:
                best_roc_auc = metrics["roc_auc"]
                best_model = tuned_model
                best_model_name = name
                best_metrics = metrics
                best_params = search.best_params_

    # Save best model pipeline using joblib
    joblib.dump(best_model, MODEL_PATH)
    print(f"\nBest model selected: {best_model_name} (Test ROC-AUC = {best_roc_auc:.3f})")
    print(f"Saved best model pipeline to: {MODEL_PATH}")

    # Save metadata JSON for easy inspection and API reporting
    metadata = {
        "best_model": best_model_name,
        "best_params": {k: (int(v) if isinstance(v, np.integer) else
                            float(v) if isinstance(v, np.floating) else v)
                        for k, v in best_params.items()},
        "metrics": {k: round(v, 3) for k, v in best_metrics.items()},
        "features": feature_cols,
        "all_results": results_summary,
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to: {METADATA_PATH}")


if __name__ == "__main__":
    train_and_track()
