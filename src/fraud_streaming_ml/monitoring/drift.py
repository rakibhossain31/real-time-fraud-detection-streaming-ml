from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
NUMERIC_MONITOR_COLUMNS = ["amount","account_age_days","prior_transactions_24h","prior_declines_24h","avg_amount_30d","num_cards_last_30d","ip_risk_score"]
CATEGORICAL_MONITOR_COLUMNS = ["merchant_category","merchant_country","customer_country","device_type","payment_method"]

def population_stability_index(reference: pd.Series, current: pd.Series, buckets: int = 10) -> float:
    ref = pd.to_numeric(reference, errors="coerce").dropna(); cur = pd.to_numeric(current, errors="coerce").dropna()
    if ref.empty or cur.empty: return 0.0
    breakpoints = np.unique(np.quantile(ref, np.linspace(0,1,buckets+1)))
    if len(breakpoints) <= 2: breakpoints = np.linspace(min(ref.min(), cur.min()), max(ref.max(), cur.max()) + 1e-9, buckets + 1)
    ref_counts = np.histogram(ref, bins=breakpoints)[0]; cur_counts = np.histogram(cur, bins=breakpoints)[0]
    ref_pct = np.maximum(ref_counts / max(ref_counts.sum(), 1), 1e-6); cur_pct = np.maximum(cur_counts / max(cur_counts.sum(), 1), 1e-6)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

def categorical_shift(reference: pd.Series, current: pd.Series) -> float:
    ref_dist = reference.astype(str).value_counts(normalize=True); cur_dist = current.astype(str).value_counts(normalize=True); keys = set(ref_dist.index).union(cur_dist.index)
    return float(sum(abs(float(cur_dist.get(k, 0)) - float(ref_dist.get(k, 0))) for k in keys) / 2)

def drift_status(value: float, warning: float = 0.1, drift: float = 0.25) -> str:
    return "drift" if value >= drift else "warning" if value >= warning else "stable"

def build_drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    features = []
    for col in NUMERIC_MONITOR_COLUMNS:
        if col in reference.columns and col in current.columns:
            psi = population_stability_index(reference[col], current[col]); features.append({"feature": col, "type": "numeric", "metric": "psi", "value": round(psi,4), "status": drift_status(psi)})
    for col in CATEGORICAL_MONITOR_COLUMNS:
        if col in reference.columns and col in current.columns:
            shift = categorical_shift(reference[col], current[col]); features.append({"feature": col, "type": "categorical", "metric": "distribution_shift", "value": round(shift,4), "status": drift_status(shift, 0.08, 0.20)})
    overall = "drift" if any(i["status"] == "drift" for i in features) else "warning" if any(i["status"] == "warning" for i in features) else "stable"
    return {"overall_status": overall, "reference_rows": int(len(reference)), "current_rows": int(len(current)), "features": features}

def write_drift_report(report: dict, output_json: str | Path, output_html: str | Path | None = None) -> None:
    output_json = Path(output_json); output_json.parent.mkdir(parents=True, exist_ok=True); output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if output_html:
        rows = "\n".join(f"<tr><td>{f['feature']}</td><td>{f['type']}</td><td>{f['metric']}</td><td>{f['value']}</td><td>{f['status']}</td></tr>" for f in report.get("features", []))
        html = f"<html><body><h1>Fraud Drift Report</h1><p><b>Overall status:</b> {report['overall_status']}</p><table border='1'><tr><th>Feature</th><th>Type</th><th>Metric</th><th>Value</th><th>Status</th></tr>{rows}</table></body></html>"
        Path(output_html).parent.mkdir(parents=True, exist_ok=True); Path(output_html).write_text(html, encoding="utf-8")
