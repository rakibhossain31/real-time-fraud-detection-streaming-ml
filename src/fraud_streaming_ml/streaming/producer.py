from __future__ import annotations
import time
from ..transaction_generator import generate_transaction
from .redis_stream import RedisTransactionStream

def run_producer(rate_per_second: float = 1.0, fraud_boost: float = 1.0, max_events: int | None = None) -> None:
    stream = RedisTransactionStream(); delay = 1.0 / max(rate_per_second, 0.1); index = 0
    while max_events is None or index < max_events:
        tx = generate_transaction(index=index, fraud_boost=fraud_boost); tx.pop("is_fraud", None); msg = stream.publish(tx)
        print(f"published {tx['transaction_id']} -> {msg}", flush=True); index += 1; time.sleep(delay)
