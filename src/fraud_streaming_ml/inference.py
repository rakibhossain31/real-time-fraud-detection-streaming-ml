from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import time
from typing import Any
import joblib
import pandas as pd
from .config import Settings, get_settings
from .decisions import make_decision
from .features import build_features, reason_codes

class FraudScorer:
    def __init__(self, model_path: str | Path | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings(); self.model_path = Path(model_path or self.settings.model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}. Run scripts/train_model.py before scoring.")
        self.bundle: dict[str, Any] = joblib.load(self.model_path)
        self.pipeline = self.bundle["pipeline"]; self.model_version = self.bundle.get("model_version", "unknown"); self.threshold = float(self.bundle.get("threshold", 0.5))
    def score_one(self, transaction: dict) -> dict:
        start = time.perf_counter(); raw = dict(transaction); X = build_features(pd.DataFrame([raw]))
        probability = float(self.pipeline.predict_proba(X)[:, 1][0]); amount = float(raw.get("amount", 0.0) or 0.0)
        decision = make_decision(probability, amount, self.settings); latency_ms = round((time.perf_counter() - start) * 1000, 3)
        return {"transaction_id": str(raw.get("transaction_id", "unknown")), "customer_id": str(raw.get("customer_id", "unknown")), "fraud_probability": round(probability, 6), "risk_level": decision.risk_level, "decision": decision.decision, "recommended_action": decision.recommended_action, "expected_loss_prevented": decision.expected_loss_prevented, "top_reasons": reason_codes(raw, probability), "model_version": self.model_version, "latency_ms": latency_ms}
    def score_dataframe(self, transactions: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame([self.score_one(row) for row in transactions.to_dict(orient="records")])

@lru_cache(maxsize=1)
def get_scorer_cached(model_path: str | None = None) -> FraudScorer:
    return FraudScorer(model_path=model_path)
