from __future__ import annotations
import argparse, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from fraud_streaming_ml.monitoring.drift import build_drift_report, write_drift_report

def main() -> None:
    p = argparse.ArgumentParser(description="Generate drift report."); p.add_argument("--reference", default="data/reference/reference_transactions.csv"); p.add_argument("--current", default="data/stream/current_transactions.csv"); p.add_argument("--output-json", default="reports/drift_report.json"); p.add_argument("--output-html", default="reports/drift_report.html"); args = p.parse_args()
    report = build_drift_report(pd.read_csv(args.reference), pd.read_csv(args.current)); write_drift_report(report, args.output_json, args.output_html); print(f"Overall drift status: {report['overall_status']}")
if __name__ == "__main__": main()
