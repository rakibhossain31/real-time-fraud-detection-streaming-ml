from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from fraud_streaming_ml.storage import FraudDatabase

def main() -> None:
    p = argparse.ArgumentParser(description="Show feedback availability for retraining."); p.add_argument("--db", default="fraud_monitoring.db"); a = p.parse_args(); db = FraudDatabase(a.db); feedback = db.table("feedback", limit=100000); predictions = db.table("predictions", limit=100000); print(json.dumps({"feedback_rows": len(feedback), "prediction_rows": len(predictions), "message": "Join feedback labels with prediction raw_payload, create labeled CSV, then retrain using scripts/train_model.py --input labeled_data.csv"}, indent=2))
if __name__ == "__main__": main()
