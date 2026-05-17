from __future__ import annotations
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json, random
import numpy as np
import pandas as pd

MERCHANT_CATEGORIES = ["grocery","electronics","travel","restaurant","digital_goods","fuel","luxury","money_transfer","pharmacy","other"]
DEVICE_TYPES = ["mobile","desktop","tablet","unknown"]
PAYMENT_METHODS = ["card","wallet","bank_transfer","virtual_card"]
COUNTRIES = ["US","CA","GB","DE","FR","MX","BR","IN","NG","SG"]

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))

def fraud_probability(row: dict) -> float:
    amount_ratio = row["amount"] / max(row["avg_amount_30d"], 1)
    score = -4.2
    score += 1.2 if row["amount"] > 500 else 0
    score += 1.5 if amount_ratio > 5 else 0
    score += 1.2 if row["merchant_country"] != row["customer_country"] else 0
    score += 1.0 if row["merchant_category"] in {"luxury", "digital_goods", "money_transfer"} else 0
    score += 1.0 if row["prior_declines_24h"] >= 2 else 0
    score += 0.8 if row["prior_transactions_24h"] >= 8 else 0
    score += 0.9 if row["account_age_days"] < 30 else 0
    score += 0.8 if row["num_cards_last_30d"] >= 3 else 0
    score += 2.0 * row["ip_risk_score"]
    score += 0.7 if row["device_type"] == "unknown" else 0
    return float(_sigmoid(score))

def generate_transaction(index: int, fraud_boost: float = 1.0, seed: int | None = None) -> dict:
    rng = random.Random(seed if seed is not None else index + random.randint(1, 1_000_000))
    customer_country = rng.choices(COUNTRIES, weights=[60,8,8,6,5,4,3,3,2,1])[0]
    merchant_country = customer_country if rng.random() > 0.12 * fraud_boost else rng.choice(COUNTRIES)
    category = rng.choices(MERCHANT_CATEGORIES, weights=[20,11,7,18,10,8,4,3,8,11])[0]
    avg_amount = round(max(5, rng.lognormvariate(4.1, 0.7)), 2)
    amount = rng.lognormvariate(np.log(max(avg_amount, 1)), 0.85)
    if rng.random() < 0.08 * fraud_boost:
        amount *= rng.uniform(4, 12)
    row = {
        "transaction_id": f"txn_{index:08d}", "customer_id": f"cust_{rng.randint(1,5000):06d}",
        "timestamp": (datetime.now(timezone.utc) - timedelta(seconds=rng.randint(0,86400))).isoformat(),
        "amount": round(float(min(amount, 5000)), 2), "merchant_category": category,
        "merchant_country": merchant_country, "customer_country": customer_country,
        "device_type": rng.choices(DEVICE_TYPES, weights=[65,24,8,3])[0],
        "payment_method": rng.choices(PAYMENT_METHODS, weights=[68,20,8,4])[0],
        "account_age_days": int(max(0, rng.expovariate(1/600))),
        "prior_transactions_24h": int(rng.choices(range(15), weights=[5,20,20,15,10,8,6,4,3,2,2,2,1,1,1])[0]),
        "prior_declines_24h": int(rng.choices(range(6), weights=[75,13,6,3,2,1])[0]),
        "avg_amount_30d": avg_amount, "num_cards_last_30d": int(rng.choices(range(1,6), weights=[70,18,7,3,2])[0]),
        "ip_risk_score": round(float(np.clip(rng.betavariate(1.2, 6.0) * fraud_boost, 0, 1)), 4),
    }
    p = min(fraud_probability(row) * fraud_boost, 0.98)
    row["is_fraud"] = int(rng.random() < p)
    row["is_foreign_transaction"] = row["merchant_country"] != row["customer_country"]
    return row

def generate_transactions(n_rows: int = 1000, fraud_boost: float = 1.0, seed: int = 42) -> pd.DataFrame:
    random.seed(seed); np.random.seed(seed)
    return pd.DataFrame([generate_transaction(i, fraud_boost, seed + i) for i in range(n_rows)])

def write_sample_files(output_dir: str | Path = "data/sample") -> None:
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    row = generate_transaction(1, fraud_boost=2.0, seed=123); row.pop("is_fraud", None)
    (out / "sample_transaction.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    generate_transactions(100, seed=7).to_csv(out / "sample_transactions.csv", index=False)
