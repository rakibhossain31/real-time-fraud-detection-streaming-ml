from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Settings:
    model_path: Path = Path(os.getenv("MODEL_PATH", "artifacts/fraud_model.joblib"))
    metadata_path: Path = Path(os.getenv("METADATA_PATH", "artifacts/model_metadata.json"))
    db_path: Path = Path(os.getenv("DB_PATH", "fraud_monitoring.db"))
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    stream_name: str = os.getenv("STREAM_NAME", "transactions")
    consumer_group: str = os.getenv("CONSUMER_GROUP", "fraud-scorers")
    consumer_name: str = os.getenv("CONSUMER_NAME", "consumer-1")
    api_key: str | None = os.getenv("FRAUD_API_KEY")
    low_threshold: float = float(os.getenv("LOW_RISK_THRESHOLD", "0.20"))
    medium_threshold: float = float(os.getenv("MEDIUM_RISK_THRESHOLD", "0.50"))
    high_threshold: float = float(os.getenv("HIGH_RISK_THRESHOLD", "0.80"))
    chargeback_fee: float = float(os.getenv("CHARGEBACK_FEE", "25.0"))
    manual_review_cost: float = float(os.getenv("MANUAL_REVIEW_COST", "3.0"))
    step_up_auth_cost: float = float(os.getenv("STEP_UP_AUTH_COST", "0.35"))

def get_settings() -> Settings:
    return Settings()
