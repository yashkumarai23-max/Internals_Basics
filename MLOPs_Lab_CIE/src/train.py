"""
Task 1 — Experiment Tracking & Model Comparison
Trains Ridge and RandomForest models, logs to MLflow, saves best model.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

EXPERIMENT_NAME = "coinpulse-gas-fee-gwei"
FEATURES = ["network_congestion", "txn_size_bytes", "is_priority", "block_fullness_pct"]
TARGET = "gas_fee_gwei"


def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    # MAPE — guard against zero targets
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
    return {"mae": round(mae, 4), "rmse": round(rmse, 4),
            "r2": round(r2, 4), "mape": round(mape, 4)}


def train_and_log(model, model_name, X_train, X_test, y_train, y_test, params, random_state=42):
    with mlflow.start_run(run_name=model_name) as run:
        mlflow.set_tag("experiment_type", "baseline_comparison")
        mlflow.log_params(params)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = compute_metrics(y_test.values, y_pred)

        mlflow.log_metric("mae", metrics["mae"])
        mlflow.log_metric("rmse", metrics["rmse"])
        mlflow.log_metric("r2", metrics["r2"])
        mlflow.log_metric("mape", metrics["mape"])

        mlflow.sklearn.log_model(model, artifact_path="model")

        run_id = run.info.run_id

    return metrics, run_id, model


def main():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # Set / create MLflow experiment
    mlflow.set_tracking_uri(f"file://{os.path.join(BASE_DIR, 'mlruns')}")
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        mlflow.create_experiment(EXPERIMENT_NAME)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # ── Ridge ──────────────────────────────────────────────────────────────────
    ridge_params = {"alpha": 1.0, "random_state": 42}
    ridge_model = Ridge(alpha=ridge_params["alpha"], random_state=ridge_params["random_state"])
    ridge_metrics, ridge_run_id, ridge_fitted = train_and_log(
        ridge_model, "Ridge", X_train, X_test, y_train, y_test, ridge_params)

    # ── RandomForest ───────────────────────────────────────────────────────────
    rf_params = {"n_estimators": 100, "random_state": 42, "max_depth": 10}
    rf_model = RandomForestRegressor(
        n_estimators=rf_params["n_estimators"],
        random_state=rf_params["random_state"],
        max_depth=rf_params["max_depth"])
    rf_metrics, rf_run_id, rf_fitted = train_and_log(
        rf_model, "RandomForest", X_train, X_test, y_train, y_test, rf_params)

    # ── Determine best model ───────────────────────────────────────────────────
    models_result = [
        {"name": "Ridge", **ridge_metrics},
        {"name": "RandomForest", **rf_metrics},
    ]
    best_name = "Ridge" if ridge_metrics["mae"] <= rf_metrics["mae"] else "RandomForest"
    best_mae = ridge_metrics["mae"] if best_name == "Ridge" else rf_metrics["mae"]
    best_model_obj = ridge_fitted if best_name == "Ridge" else rf_fitted
    best_run_id = ridge_run_id if best_name == "Ridge" else rf_run_id

    # Save best model to disk for use in Tasks 2–4
    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(best_model_obj, f)

    # Also save run_id for later tasks
    meta = {"best_model_name": best_name, "best_run_id": best_run_id,
            "best_mae": best_mae, "ridge_run_id": ridge_run_id, "rf_run_id": rf_run_id}
    with open(os.path.join(MODELS_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # ── Write step1_s1.json ────────────────────────────────────────────────────
    result = {
        "experiment_name": EXPERIMENT_NAME,
        "models": models_result,
        "best_model": best_name,
        "best_metric_name": "mae",
        "best_metric_value": best_mae,
    }
    out_path = os.path.join(RESULTS_DIR, "step1_s1.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    print(f"\n✅  step1_s1.json saved → {out_path}")
    print(f"✅  best_model.pkl saved → {model_path}")
    return result


if __name__ == "__main__":
    main()
