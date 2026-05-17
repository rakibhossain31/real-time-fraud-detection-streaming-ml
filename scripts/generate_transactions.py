from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from fraud_streaming_ml.transaction_generator import generate_transactions, write_sample_files

def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic transaction data."); p.add_argument("--rows", type=int, default=1000); p.add_argument("--output", default="data/sample/sample_transactions.csv"); p.add_argument("--fraud-boost", type=float, default=1.0); args = p.parse_args()
    df = generate_transactions(args.rows, fraud_boost=args.fraud_boost); output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True); df.to_csv(output, index=False); write_sample_files(output.parent); print(f"Wrote {len(df)} rows to {output}")
if __name__ == "__main__": main()
