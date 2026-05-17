from __future__ import annotations
import json
from typing import Iterator
try:
    import redis
except Exception:
    redis = None
from ..config import get_settings

class RedisTransactionStream:
    def __init__(self, redis_url: str | None = None, stream_name: str | None = None) -> None:
        if redis is None: raise RuntimeError("redis package is not installed. Install requirements.txt to use streaming mode.")
        settings = get_settings(); self.stream_name = stream_name or settings.stream_name; self.client = redis.Redis.from_url(redis_url or settings.redis_url, decode_responses=True)
    def publish(self, transaction: dict) -> str:
        return self.client.xadd(self.stream_name, {"payload": json.dumps(transaction, default=str)})
    def ensure_group(self, group_name: str) -> None:
        try: self.client.xgroup_create(self.stream_name, group_name, id="0", mkstream=True)
        except Exception as exc:
            if "BUSYGROUP" not in str(exc): raise
    def consume(self, group_name: str, consumer_name: str, block_ms: int = 5000, count: int = 10) -> Iterator[tuple[str, dict]]:
        self.ensure_group(group_name)
        while True:
            messages = self.client.xreadgroup(group_name, consumer_name, {self.stream_name: ">"}, count=count, block=block_ms)
            if not messages: continue
            for _, stream_messages in messages:
                for message_id, fields in stream_messages:
                    yield message_id, json.loads(fields["payload"])
    def ack(self, group_name: str, message_id: str) -> None:
        self.client.xack(self.stream_name, group_name, message_id)
