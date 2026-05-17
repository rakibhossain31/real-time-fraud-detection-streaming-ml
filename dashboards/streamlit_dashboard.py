from __future__ import annotations
from pathlib import Path
import json, sys
import pandas as pd
import plotly.express as px
import streamlit as st
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from fraud_streaming_ml.storage import FraudDatabase

st.set_page_config(page_title="Fraud Detection Monitoring", layout="wide")
st.title("Real-Time Fraud Detection Monitoring")
st.caption("Predictions, alerts, feedback, drift, and model metadata.")
DB_PATH = st.sidebar.text_input("SQLite database path", "fraud_monitoring.db")
db = FraudDatabase(DB_PATH); summary = db.summary()
cols = st.columns(5)
cols[0].metric("Predictions", summary["total_predictions"]); cols[1].metric("High/Critical", summary["high_or_critical_risk"]); cols[2].metric("Avg probability", summary["average_fraud_probability"]); cols[3].metric("Avg latency ms", summary["average_latency_ms"]); cols[4].metric("Open alerts", summary["open_alerts"])
predictions = db.table("predictions", limit=5000); alerts = db.table("alerts", limit=1000); feedback = db.table("feedback", limit=1000)
st.header("Prediction Overview")
if predictions.empty:
    st.info("No predictions yet. Run scripts/run_demo.py or start the consumer.")
else:
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.histogram(predictions, x="fraud_probability", nbins=30, title="Fraud Probability Distribution"), use_container_width=True)
    counts = predictions["risk_level"].value_counts().reset_index(); counts.columns = ["risk_level", "count"]
    c2.plotly_chart(px.bar(counts, x="risk_level", y="count", title="Risk Level Counts"), use_container_width=True)
    st.dataframe(predictions.head(100), use_container_width=True)
st.header("Alerts")
st.dataframe(alerts.head(100), use_container_width=True) if not alerts.empty else st.info("No alerts yet.")
st.header("Feedback")
st.dataframe(feedback.head(100), use_container_width=True) if not feedback.empty else st.info("No feedback yet.")
st.header("Drift Report")
drift_path = Path("reports/drift_report.json")
if drift_path.exists():
    report = json.loads(drift_path.read_text(encoding="utf-8")); st.write(f"Overall drift status: **{report['overall_status']}**"); st.dataframe(pd.DataFrame(report.get("features", [])), use_container_width=True)
else: st.info("No drift report found. Run scripts/monitor_drift.py or scripts/run_demo.py.")
st.header("Model Metadata")
metadata_path = Path("artifacts/model_metadata.json")
st.json(json.loads(metadata_path.read_text(encoding="utf-8"))) if metadata_path.exists() else st.info("No model metadata found. Train the model first.")
