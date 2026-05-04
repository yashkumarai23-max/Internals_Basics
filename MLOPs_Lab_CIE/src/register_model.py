"""
Task 3 — Model Versioning
Registers the best model from Task 1 into the MLflow Model Registry.
Saves results/step3_s6.json.
"""

import json
import os
import mlflow
from mlflow import MlflowClient

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

REGISTERED_MODEL_NAME = "coinpulse-gas-fee-gwei-predictor"
TRACKING_URI = f"file://{os.path.join(BASE_DIR, 'mlruns')}"


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    # Load meta from Task 1
    meta_path = os.path.join(MODELS_DIR, "meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            "models/meta.json not found — run src/train.py first (Task 1).")
    with open(meta_path) as f:
        meta = json.load(f)

    best_run_id = meta["best_run_id"]
    best_mae = meta["best_mae"]

    # Get the artifact URI for the logged model from the best run
    run = client.get_run(best_run_id)
    artifact_uri = run.info.artifact_uri
    model_uri = f"{artifact_uri}/model"

    # Ensure registered model exists
    try:
        client.create_registered_model(REGISTERED_MODEL_NAME)
        print(f"Created registered model: {REGISTERED_MODEL_NAME}")
    except mlflow.exceptions.MlflowException:
        print(f"Registered model already exists: {REGISTERED_MODEL_NAME}")

    # Register model version
    mv = client.create_model_version(
        name=REGISTERED_MODEL_NAME,
        source=model_uri,
        run_id=best_run_id,
        description=f"Best model from Task 1 (MAE={best_mae})",
    )
    version_number = int(mv.version)
    print(f"Registered model version: {version_number}")

    result = {
        "registered_model_name": REGISTERED_MODEL_NAME,
        "version": version_number,
        "run_id": best_run_id,
        "source_metric": "mae",
        "source_metric_value": best_mae,
    }

    out_path = os.path.join(RESULTS_DIR, "step3_s6.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    print(f"\n✅  step3_s6.json saved → {out_path}")
    return result


if __name__ == "__main__":
    main()
