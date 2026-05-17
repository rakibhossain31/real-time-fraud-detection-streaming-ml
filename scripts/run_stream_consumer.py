from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from fraud_streaming_ml.streaming.consumer import run_consumer

def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--max-events", type=int, default=None); a = p.parse_args(); run_consumer(a.max_events)
if __name__ == "__main__": main()
