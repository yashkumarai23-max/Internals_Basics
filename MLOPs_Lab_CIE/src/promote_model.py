"""
Task 4 — Model Promotion
Trains a challenger model (random_state=99), registers as v2,
compares with v1, assigns "live" alias to the winner.
Saves results/step4_s7.json.
"""

import json
import os
import pickle
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

EXPERIMENT_NAME = "coinpulse-gas-fee-gwei"
REGISTERED_MODEL_NAME = "coinpulse-gas-fee-gwei-predictor"
TRACKING_URI = f"file://{os.path.join(BASE_DIR, 'mlruns')}"
FEATURES = ["network_congestion", "txn_size_bytes", "is_priority", "block_fullness_pct"]
TARGET = "gas_fee_gwei"
ALIAS = "live"


def train_challenger(X_train, X_test, y_train, y_test):
    """Train challenger model with random_state=99."""
    params = {"n_estimators": 100, "random_state": 99, "max_depth": 10}
    model = RandomForestRegressor(**params)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = round(float(mean_absolute_error(y_test, y_pred)), 4)
    return model, mae, params


def get_champion_mae(client, step3_path):
    """Retrieve champion (v1) MAE from step3 results."""
    with open(step3_path) as f:
        step3 = json.load(f)
    return step3["source_metric_value"], step3["version"]


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    # Load training data
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # Get champion info
    step3_path = os.path.join(RESULTS_DIR, "step3_s6.json")
    if not os.path.exists(step3_path):
        raise FileNotFoundError("Run Task 3 first (register_model.py)")
    champion_mae, champion_version = get_champion_mae(client, step3_path)
    print(f"Champion v{champion_version} MAE: {champion_mae}")

    # ── Assign "live" alias to champion (v1) first ─────────────────────────────
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=ALIAS,
        version=str(champion_version),
    )
    print(f"Assigned alias '{ALIAS}' → version {champion_version}")

    # ── Train challenger (random_state=99) ─────────────────────────────────────
    challenger_model, challenger_mae, challenger_params = train_challenger(
        X_train, X_test, y_train, y_test)
    print(f"Challenger MAE: {challenger_mae}")

    # Log challenger to MLflow
    with mlflow.start_run(run_name="RandomForest_challenger_rs99") as run:
        mlflow.set_tag("experiment_type", "challenger")
        mlflow.log_params(challenger_params)
        mlflow.log_metric("mae", challenger_mae)
        mlflow.sklearn.log_model(challenger_model, artifact_path="model")
        challenger_run_id = run.info.run_id
        challenger_artifact_uri = run.info.artifact_uri

    # Register challenger as version 2
    challenger_model_uri = f"{challenger_artifact_uri}/model"
    mv2 = client.create_model_version(
        name=REGISTERED_MODEL_NAME,
        source=challenger_model_uri,
        run_id=challenger_run_id,
        description=f"Challenger model random_state=99 (MAE={challenger_mae})",
    )
    challenger_version = int(mv2.version)
    print(f"Registered challenger as version {challenger_version}")

    # ── Promotion decision ─────────────────────────────────────────────────────
    if challenger_mae < champion_mae:
        # Challenger is better → move alias
        client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias=ALIAS,
            version=str(challenger_version),
        )
        action = "promoted"
        print(f"Challenger is better → alias '{ALIAS}' moved to v{challenger_version}")
    else:
        action = "kept"
        print(f"Champion is better → alias '{ALIAS}' stays on v{champion_version}")

    result = {
        "registered_model_name": REGISTERED_MODEL_NAME,
        "alias_name": ALIAS,
        "champion_version": champion_version,
        "challenger_version": challenger_version,
        "champion_mae": champion_mae,
        "challenger_mae": challenger_mae,
        "action": action,
    }

    out_path = os.path.join(RESULTS_DIR, "step4_s7.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    print(f"\n✅  step4_s7.json saved → {out_path}")
    return result


if __name__ == "__main__":
    main()
