"""
Task 2 — Docker CLI Predictor
Loads the saved best model and predicts gas_fee_gwei from CLI arguments.

Usage:
    python predict_cli.py --network_congestion 0.7 --txn_size_bytes 1310 \
                          --is_priority 0 --block_fullness_pct 68.1
"""

import argparse
import json
import os
import pickle
import numpy as np

# Path works both locally and inside Docker (WORKDIR /app)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

FEATURES = ["network_congestion", "txn_size_bytes", "is_priority", "block_fullness_pct"]
IMAGE_NAME = "coinpulse-predictor"
IMAGE_TAG = "v1"
BASE_IMAGE = "python:3.12-slim"


def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict(model, network_congestion, txn_size_bytes, is_priority, block_fullness_pct):
    X = np.array([[network_congestion, txn_size_bytes, is_priority, block_fullness_pct]])
    return float(model.predict(X)[0])


def main():
    parser = argparse.ArgumentParser(description="CoinPulse Gas Fee Predictor")
    parser.add_argument("--network_congestion", type=float, required=True)
    parser.add_argument("--txn_size_bytes", type=float, required=True)
    parser.add_argument("--is_priority", type=int, required=True)
    parser.add_argument("--block_fullness_pct", type=float, required=True)
    args = parser.parse_args()

    model = load_model()
    prediction = predict(
        model,
        args.network_congestion,
        args.txn_size_bytes,
        args.is_priority,
        args.block_fullness_pct,
    )

    result = {
        "image_name": IMAGE_NAME,
        "image_tag": IMAGE_TAG,
        "base_image": BASE_IMAGE,
        "test_input": {
            "network_congestion": args.network_congestion,
            "txn_size_bytes": args.txn_size_bytes,
            "is_priority": args.is_priority,
            "block_fullness_pct": args.block_fullness_pct,
        },
        "prediction": round(prediction, 4),
    }

    print(json.dumps(result, indent=2))

    # Save results/step2_s3.json if results dir exists (local run)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "step2_s3.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    main()
