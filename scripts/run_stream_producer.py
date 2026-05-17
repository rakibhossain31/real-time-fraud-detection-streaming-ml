from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from fraud_streaming_ml.streaming.producer import run_producer

def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--rate-per-second", type=float, default=1.0); p.add_argument("--fraud-boost", type=float, default=1.0); p.add_argument("--max-events", type=int, default=None); a = p.parse_args(); run_producer(a.rate_per_second, a.fraud_boost, a.max_events)
if __name__ == "__main__": main()
