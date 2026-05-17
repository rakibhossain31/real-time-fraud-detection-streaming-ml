from __future__ import annotations
from ..config import get_settings
from ..inference import FraudScorer
from ..storage import FraudDatabase
from .redis_stream import RedisTransactionStream

def run_consumer(max_events: int | None = None) -> None:
    settings = get_settings(); stream = RedisTransactionStream(); scorer = FraudScorer(settings.model_path); db = FraudDatabase(settings.db_path); count = 0
    for message_id, transaction in stream.consume(settings.consumer_group, settings.consumer_name):
        result = scorer.score_one(transaction); db.log_prediction(transaction, result); stream.ack(settings.consumer_group, message_id); count += 1
        print(f"scored {result['transaction_id']} p={result['fraud_probability']:.4f} decision={result['decision']}", flush=True)
        if max_events is not None and count >= max_events: break
