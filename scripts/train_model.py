from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from fraud_streaming_ml.training.train import train_model
from fraud_streaming_ml.storage import FraudDatabase

def main() -> None:
    parser = argparse.ArgumentParser(description="Train fraud detection model.")
    parser.add_argument("--rows", type=int, default=15000); parser.add_argument("--input", default=None)
    parser.add_argument("--model-output", default="artifacts/fraud_model.joblib"); parser.add_argument("--metadata-output", default="artifacts/model_metadata.json")
    args = parser.parse_args()
    metadata = train_model(rows=args.rows, input_csv=args.input, output_model=args.model_output, metadata_path=args.metadata_output)
    FraudDatabase().register_model(metadata); print(json.dumps(metadata, indent=2))
if __name__ == "__main__": main()
