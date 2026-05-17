from __future__ import annotations
import argparse, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from fraud_streaming_ml.inference import FraudScorer
from fraud_streaming_ml.storage import FraudDatabase

def main() -> None:
    p = argparse.ArgumentParser(description="Score a CSV file of transactions."); p.add_argument("--input", required=True); p.add_argument("--output", default="data/stream/current_transactions.csv"); p.add_argument("--model", default="artifacts/fraud_model.joblib"); p.add_argument("--log-db", action="store_true"); args = p.parse_args()
    df = pd.read_csv(args.input); scorer = FraudScorer(args.model); result = scorer.score_dataframe(df.drop(columns=["is_fraud"], errors="ignore")); merged = pd.concat([df.reset_index(drop=True), result.reset_index(drop=True)], axis=1)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True); merged.to_csv(output, index=False)
    if args.log_db:
        db = FraudDatabase()
        for raw, score in zip(df.to_dict(orient="records"), result.to_dict(orient="records")): db.log_prediction(raw, score)
    print(f"Scored {len(df)} rows and wrote {output}")
if __name__ == "__main__": main()
