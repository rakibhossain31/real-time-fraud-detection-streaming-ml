from __future__ import annotations
import numpy as np
import pandas as pd

CATEGORICAL_FEATURES = ["merchant_category","merchant_country","customer_country","device_type","payment_method"]
NUMERIC_FEATURES = ["amount","account_age_days","prior_transactions_24h","prior_declines_24h","avg_amount_30d","num_cards_last_30d","ip_risk_score","amount_to_avg_ratio","is_foreign_transaction","velocity_risk","new_account_risk","decline_risk","high_amount_flag","risky_category_flag"]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    defaults = {"amount":0.0,"account_age_days":365,"prior_transactions_24h":0,"prior_declines_24h":0,"avg_amount_30d":1.0,"num_cards_last_30d":1,"ip_risk_score":0.0,"merchant_category":"other","merchant_country":"US","customer_country":"US","device_type":"unknown","payment_method":"card"}
    for c, d in defaults.items():
        if c not in data.columns: data[c] = d
        data[c] = data[c].fillna(d)
    for c in ["merchant_country", "customer_country"]:
        data[c] = data[c].astype(str).str.upper().str[:2]
    data["is_foreign_transaction"] = data.get("is_foreign_transaction", data["merchant_country"] != data["customer_country"]).astype(int)
    data["amount_to_avg_ratio"] = data["amount"].astype(float) / np.maximum(data["avg_amount_30d"].astype(float), 1.0)
    data["velocity_risk"] = (data["prior_transactions_24h"].astype(float) >= 8).astype(int)
    data["new_account_risk"] = (data["account_age_days"].astype(float) < 30).astype(int)
    data["decline_risk"] = (data["prior_declines_24h"].astype(float) >= 2).astype(int)
    data["high_amount_flag"] = (data["amount"].astype(float) > 500).astype(int)
    data["risky_category_flag"] = data["merchant_category"].isin(["luxury", "digital_goods", "money_transfer"]).astype(int)
    for c in CATEGORICAL_FEATURES:
        data[c] = data[c].astype(str).fillna("unknown")
    for c in NUMERIC_FEATURES:
        data[c] = pd.to_numeric(data[c], errors="coerce").fillna(0.0)
    return data[MODEL_FEATURES]

def reason_codes(raw: dict, probability: float) -> list[str]:
    reasons = []
    amount = float(raw.get("amount", 0) or 0); avg = max(float(raw.get("avg_amount_30d", 1) or 1), 1)
    if amount > 500: reasons.append("large_amount")
    if amount / avg > 5: reasons.append("amount_much_higher_than_customer_average")
    if str(raw.get("merchant_country", "US")).upper() != str(raw.get("customer_country", "US")).upper(): reasons.append("foreign_transaction")
    if raw.get("merchant_category") in {"luxury", "digital_goods", "money_transfer"}: reasons.append("risky_merchant_category")
    if int(raw.get("prior_transactions_24h", 0) or 0) >= 8: reasons.append("high_transaction_velocity")
    if int(raw.get("prior_declines_24h", 0) or 0) >= 2: reasons.append("recent_declines")
    if int(raw.get("account_age_days", 365) or 365) < 30: reasons.append("new_account")
    if float(raw.get("ip_risk_score", 0) or 0) >= 0.6: reasons.append("high_ip_risk")
    if probability >= 0.8 and not reasons: reasons.append("model_detected_combined_risk_pattern")
    if not reasons: reasons.append("no_major_risk_indicator")
    return reasons[:5]
