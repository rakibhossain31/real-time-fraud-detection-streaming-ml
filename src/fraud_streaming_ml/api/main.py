from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Annotated
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ..config import get_settings
from ..inference import FraudScorer, get_scorer_cached
from ..schemas.transaction import FeedbackRequest, FeedbackResponse, ScoreResponse, Transaction
from ..storage import FraudDatabase
from ..transaction_generator import generate_transaction

settings = get_settings()
app = FastAPI(title="Real-Time Fraud Detection API", description="Streaming ML fraud scoring service with monitoring and feedback logging.", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
_runtime = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "request_count": 0, "score_count": 0, "error_count": 0, "total_latency_ms": 0.0}

def verify_api_key(authorization: Annotated[str | None, Header()] = None) -> None:
    if settings.api_key and authorization != f"Bearer {settings.api_key}":
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

def get_db() -> FraudDatabase:
    return FraudDatabase(settings.db_path)

def get_scorer() -> FraudScorer:
    try:
        return get_scorer_cached(str(settings.model_path))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

@app.middleware("http")
async def count_requests(request, call_next):
    start = time.perf_counter(); _runtime["request_count"] += 1
    try:
        return await call_next(request)
    except Exception:
        _runtime["error_count"] += 1; raise
    finally:
        _runtime["total_latency_ms"] += (time.perf_counter() - start) * 1000

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "started_at_utc": _runtime["started_at_utc"], "model_exists": Path(settings.model_path).exists(), "database": str(settings.db_path)}

@app.get("/metrics")
def metrics(db: FraudDatabase = Depends(get_db)) -> dict:
    avg_latency = _runtime["total_latency_ms"] / max(_runtime["request_count"], 1)
    return {"runtime": {"request_count": int(_runtime["request_count"]), "score_count": int(_runtime["score_count"]), "error_count": int(_runtime["error_count"]), "average_request_latency_ms": round(float(avg_latency),3)}, "database_summary": db.summary()}

@app.post("/score", response_model=ScoreResponse, dependencies=[Depends(verify_api_key)])
def score_transaction(transaction: Transaction, scorer: FraudScorer = Depends(get_scorer), db: FraudDatabase = Depends(get_db)) -> dict:
    raw = transaction.model_dump(mode="json"); result = scorer.score_one(raw); db.log_prediction(raw, result); _runtime["score_count"] += 1; return result

@app.post("/score/sample", response_model=ScoreResponse)
def score_sample(scorer: FraudScorer = Depends(get_scorer), db: FraudDatabase = Depends(get_db)) -> dict:
    raw = generate_transaction(index=int(time.time()), fraud_boost=2.5); raw.pop("is_fraud", None)
    result = scorer.score_one(raw); db.log_prediction(raw, result); _runtime["score_count"] += 1; return result

@app.post("/score/batch")
def score_batch(transactions: list[Transaction], scorer: FraudScorer = Depends(get_scorer), db: FraudDatabase = Depends(get_db)) -> dict:
    results = []
    for transaction in transactions:
        raw = transaction.model_dump(mode="json"); result = scorer.score_one(raw); db.log_prediction(raw, result); results.append(result)
    _runtime["score_count"] += len(results)
    return {"rows_scored": len(results), "results": results[:20]}

@app.post("/feedback", response_model=FeedbackResponse, dependencies=[Depends(verify_api_key)])
def feedback(request: FeedbackRequest, db: FraudDatabase = Depends(get_db)) -> FeedbackResponse:
    db.log_feedback(request.transaction_id, request.actual_label, request.analyst_note); return FeedbackResponse(status="recorded", transaction_id=request.transaction_id)

@app.get("/predictions")
def get_predictions(limit: int = 100, db: FraudDatabase = Depends(get_db)) -> list[dict]:
    return db.table("predictions", limit=limit).to_dict(orient="records")

@app.get("/alerts")
def get_alerts(limit: int = 100, db: FraudDatabase = Depends(get_db)) -> list[dict]:
    return db.table("alerts", limit=limit).to_dict(orient="records")
