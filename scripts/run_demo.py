from __future__ import annotations
from pathlib import Path
import json, sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from fraud_streaming_ml.training.train import train_model
from fraud_streaming_ml.transaction_generator import generate_transactions
from fraud_streaming_ml.inference import FraudScorer
from fraud_streaming_ml.storage import FraudDatabase
from fraud_streaming_ml.monitoring.drift import build_drift_report, write_drift_report

def main() -> None:
    print("1/5 Training model..."); metadata = train_model(rows=5000); print(f"Model trained: {metadata['model_version']}")
    print("2/5 Generating current shifted transactions..."); current = generate_transactions(500, fraud_boost=1.8, seed=2026); p = Path("data/stream/current_transactions.csv"); p.parent.mkdir(parents=True, exist_ok=True); current.to_csv(p, index=False)
    print("3/5 Scoring and logging..."); scorer = FraudScorer("artifacts/fraud_model.joblib"); db = FraudDatabase("fraud_monitoring.db")
    for raw in current.drop(columns=["is_fraud"], errors="ignore").head(200).to_dict(orient="records"):
        db.log_prediction(raw, scorer.score_one(raw))
    print("4/5 Creating drift report..."); ref = pd.read_csv("data/reference/reference_transactions.csv"); report = build_drift_report(ref, current); write_drift_report(report, "reports/drift_report.json", "reports/drift_report.html")
    print("5/5 Demo complete."); print(json.dumps({"database_summary": db.summary(), "drift_status": report["overall_status"]}, indent=2))
if __name__ == "__main__": main()
