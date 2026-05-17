# Real-Time Fraud Detection System with Streaming ML and Model Monitoring

Production-style fraud detection project that scores financial transactions in real time, logs predictions, raises alerts, collects feedback, monitors drift, and supports retraining.

## What is included

- Synthetic transaction generator with fraud labels
- Feature engineering shared by training and inference
- Scikit-learn fraud model training pipeline
- Cost-aware risk decision layer
- FastAPI prediction service
- Redis Streams producer and consumer
- SQLite monitoring database
- Streamlit monitoring dashboard
- Batch scoring
- Drift monitoring with PSI and categorical distribution shift
- Analyst feedback loop
- Docker and Docker Compose
- GitHub Actions CI
- Automated tests

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/train_model.py --rows 15000
python scripts/run_demo.py
```

Start the API:

```bash
PYTHONPATH=src uvicorn fraud_streaming_ml.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open:

```text
http://127.0.0.1:8000/docs
http://127.0.0.1:8000/health
http://127.0.0.1:8000/metrics
```

Start dashboard:

```bash
PYTHONPATH=src streamlit run dashboards/streamlit_dashboard.py
```

Run streaming mode:

```bash
docker compose up --build
```

Run tests:

```bash
pytest -q
```

## Architecture

```text
Transaction Producer -> Redis Stream -> Consumer -> ML Scorer -> Decision Layer
                                                       |
                                                       v
                                       SQLite predictions, alerts, feedback
                                                       |
                                                       v
                                      FastAPI + Streamlit + Drift Reports
```

## Resume line

**Real-Time Fraud Detection System with Streaming ML and Model Monitoring**  
Built a production-style fraud detection platform using streaming transaction ingestion, ML-based risk scoring, FastAPI serving, SQLite prediction logging, live dashboarding, feedback capture, drift monitoring, Docker deployment, and CI testing.
