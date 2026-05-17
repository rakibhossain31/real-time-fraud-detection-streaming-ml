from fraud_streaming_ml.storage import FraudDatabase
from fraud_streaming_ml.monitoring.drift import build_drift_report
from fraud_streaming_ml.transaction_generator import generate_transactions

def test_database_logs_prediction_and_feedback(tmp_path):
    db = FraudDatabase(tmp_path / "fraud.db")
    raw = {"transaction_id": "txn_test", "customer_id": "cust_test", "amount": 100.0, "timestamp": "2026-01-01T00:00:00+00:00"}
    score = {"transaction_id": "txn_test", "customer_id": "cust_test", "fraud_probability": 0.9, "risk_level": "critical", "decision": "block_and_review", "recommended_action": "Block transaction and send to fraud analyst queue", "expected_loss_prevented": 100.0, "top_reasons": ["large_amount"], "model_version": "test", "latency_ms": 1.2}
    db.log_prediction(raw, score); db.log_feedback("txn_test", 1, "confirmed fraud"); summary = db.summary()
    assert summary["total_predictions"] == 1
    assert summary["open_alerts"] == 1
    assert summary["feedback_records"] == 1

def test_drift_report_has_status():
    ref = generate_transactions(200, seed=1); current = generate_transactions(200, fraud_boost=2.5, seed=2)
    report = build_drift_report(ref, current)
    assert report["overall_status"] in {"stable", "warning", "drift"}
    assert report["features"]
