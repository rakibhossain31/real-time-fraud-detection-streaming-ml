from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import json, sqlite3
import pandas as pd
from .config import get_settings

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id TEXT UNIQUE, customer_id TEXT, timestamp_utc TEXT, amount REAL, fraud_probability REAL, risk_level TEXT, decision TEXT, recommended_action TEXT, expected_loss_prevented REAL, top_reasons TEXT, model_version TEXT, latency_ms REAL, raw_payload TEXT);
CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id TEXT, actual_label INTEGER, analyst_note TEXT, created_at_utc TEXT);
CREATE TABLE IF NOT EXISTS alerts (id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id TEXT, risk_level TEXT, decision TEXT, fraud_probability REAL, created_at_utc TEXT, status TEXT DEFAULT 'open');
CREATE TABLE IF NOT EXISTS model_registry (id INTEGER PRIMARY KEY AUTOINCREMENT, model_version TEXT, metadata_json TEXT, registered_at_utc TEXT);
"""

class FraudDatabase:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path or get_settings().db_path)
        if self.db_path.parent != Path("."): self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()
    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)
    def initialize(self) -> None:
        with self.connect() as conn: conn.executescript(SCHEMA_SQL); conn.commit()
    def log_prediction(self, raw_payload: dict, score: dict) -> None:
        timestamp = raw_payload.get("timestamp") or datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute("""INSERT OR REPLACE INTO predictions (transaction_id, customer_id, timestamp_utc, amount, fraud_probability, risk_level, decision, recommended_action, expected_loss_prevented, top_reasons, model_version, latency_ms, raw_payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", (score["transaction_id"], score["customer_id"], str(timestamp), float(raw_payload.get("amount",0) or 0), float(score["fraud_probability"]), score["risk_level"], score["decision"], score["recommended_action"], float(score["expected_loss_prevented"]), json.dumps(score.get("top_reasons", [])), score["model_version"], float(score.get("latency_ms", 0.0)), json.dumps(raw_payload, default=str)))
            if score["risk_level"] in {"high", "critical"}:
                conn.execute("INSERT INTO alerts (transaction_id, risk_level, decision, fraud_probability, created_at_utc) VALUES (?, ?, ?, ?, ?)", (score["transaction_id"], score["risk_level"], score["decision"], float(score["fraud_probability"]), datetime.now(timezone.utc).isoformat()))
            conn.commit()
    def log_feedback(self, transaction_id: str, actual_label: int, analyst_note: str = "") -> None:
        with self.connect() as conn:
            conn.execute("INSERT INTO feedback (transaction_id, actual_label, analyst_note, created_at_utc) VALUES (?, ?, ?, ?)", (transaction_id, int(actual_label), analyst_note, datetime.now(timezone.utc).isoformat())); conn.commit()
    def register_model(self, metadata: dict) -> None:
        with self.connect() as conn:
            conn.execute("INSERT INTO model_registry (model_version, metadata_json, registered_at_utc) VALUES (?, ?, ?)", (metadata.get("model_version", "unknown"), json.dumps(metadata, default=str), datetime.now(timezone.utc).isoformat())); conn.commit()
    def table(self, name: str, limit: int = 5000) -> pd.DataFrame:
        if name not in {"predictions", "feedback", "alerts", "model_registry"}: raise ValueError(f"Unknown table: {name}")
        with self.connect() as conn: return pd.read_sql_query(f"SELECT * FROM {name} ORDER BY id DESC LIMIT ?", conn, params=(limit,))
    def summary(self) -> dict:
        with self.connect() as conn:
            cur = conn.cursor(); total = cur.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]; high = cur.execute("SELECT COUNT(*) FROM predictions WHERE risk_level IN ('high','critical')").fetchone()[0]; avg_prob = cur.execute("SELECT AVG(fraud_probability) FROM predictions").fetchone()[0] or 0.0; avg_latency = cur.execute("SELECT AVG(latency_ms) FROM predictions").fetchone()[0] or 0.0; feedback_count = cur.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]; open_alerts = cur.execute("SELECT COUNT(*) FROM alerts WHERE status='open'").fetchone()[0]
        return {"total_predictions": int(total), "high_or_critical_risk": int(high), "average_fraud_probability": round(float(avg_prob),4), "average_latency_ms": round(float(avg_latency),3), "feedback_records": int(feedback_count), "open_alerts": int(open_alerts)}
