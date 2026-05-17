from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ..features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features
from ..transaction_generator import generate_transactions, write_sample_files

def _safe(metric, y, s):
    try: return float(metric(y, s))
    except ValueError: return 0.0

def tune_threshold(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, Any]:
    best = {"threshold": 0.5, "score": -999.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    for threshold in np.linspace(0.05, 0.95, 91):
        pred = (y_score >= threshold).astype(int)
        precision = precision_score(y_true, pred, zero_division=0); recall = recall_score(y_true, pred, zero_division=0); f1 = f1_score(y_true, pred, zero_division=0)
        fpr = ((pred == 1) & (y_true == 0)).sum() / max((y_true == 0).sum(), 1)
        score = (2.0 * recall + precision) - 0.35 * fpr
        if score > best["score"]:
            best = {"threshold": round(float(threshold),4), "score": round(float(score),4), "precision": round(float(precision),4), "recall": round(float(recall),4), "f1": round(float(f1),4)}
    return best

def build_pipeline() -> Pipeline:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    preprocess = ColumnTransformer([("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)])
    model = LogisticRegression(max_iter=300, class_weight="balanced", solver="liblinear", random_state=42)
    return Pipeline([("preprocess", preprocess), ("model", model)])

def data_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()[:16]

def train_model(rows: int = 15000, input_csv: str | Path | None = None, output_model: str | Path = "artifacts/fraud_model.joblib", metadata_path: str | Path = "artifacts/model_metadata.json", reference_path: str | Path = "data/reference/reference_transactions.csv") -> dict[str, Any]:
    raw = pd.read_csv(input_csv) if input_csv else generate_transactions(rows, seed=42)
    if "is_fraud" not in raw.columns: raise ValueError("Training data must contain an 'is_fraud' target column.")
    X_raw = raw.drop(columns=["is_fraud"]); y = raw["is_fraud"].astype(int).to_numpy(); X = build_features(X_raw)
    stratify = y if len(np.unique(y)) > 1 else None
    X_train, X_temp, y_train, y_temp, raw_train, raw_temp = train_test_split(X, y, X_raw, test_size=0.30, random_state=42, stratify=stratify)
    stratify_temp = y_temp if len(np.unique(y_temp)) > 1 else None
    X_val, X_test, y_val, y_test, raw_val, raw_test = train_test_split(X_temp, y_temp, raw_temp, test_size=0.50, random_state=42, stratify=stratify_temp)
    pipeline = build_pipeline(); pipeline.fit(X_train, y_train)
    val_scores = pipeline.predict_proba(X_val)[:, 1]; threshold_info = tune_threshold(y_val, val_scores); threshold = threshold_info["threshold"]
    test_scores = pipeline.predict_proba(X_test)[:, 1]; test_pred = (test_scores >= threshold).astype(int)
    metrics = {"roc_auc": round(_safe(roc_auc_score, y_test, test_scores),4), "average_precision": round(_safe(average_precision_score, y_test, test_scores),4), "precision": round(float(precision_score(y_test, test_pred, zero_division=0)),4), "recall": round(float(recall_score(y_test, test_pred, zero_division=0)),4), "f1": round(float(f1_score(y_test, test_pred, zero_division=0)),4), "threshold": threshold, "validation_threshold_info": threshold_info, "fraud_rate_train": round(float(np.mean(y_train)),4), "fraud_rate_test": round(float(np.mean(y_test)),4)}
    model_version = f"fraud_model_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    bundle = {"pipeline": pipeline, "threshold": threshold, "model_version": model_version, "feature_names": list(X.columns), "metrics": metrics}
    output_model = Path(output_model); metadata_path = Path(metadata_path); reference_path = Path(reference_path)
    output_model.parent.mkdir(parents=True, exist_ok=True); metadata_path.parent.mkdir(parents=True, exist_ok=True); reference_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_model); raw_train.head(min(len(raw_train),5000)).to_csv(reference_path, index=False); write_sample_files("data/sample")
    metadata = {"model_version": model_version, "trained_at_utc": datetime.now(timezone.utc).isoformat(), "rows": int(len(raw)), "target": "is_fraud", "data_hash": data_hash(raw), "model_path": str(output_model), "reference_path": str(reference_path), "metrics": metrics, "features": list(X.columns)}
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
