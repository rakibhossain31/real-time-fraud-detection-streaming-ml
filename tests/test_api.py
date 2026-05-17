import importlib
from fastapi.testclient import TestClient
from fraud_streaming_ml.training.train import train_model
from fraud_streaming_ml.transaction_generator import generate_transaction

def test_api_health_and_score(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_model(rows=300, output_model="artifacts/fraud_model.joblib", metadata_path="artifacts/model_metadata.json", reference_path="data/reference/reference_transactions.csv")
    import fraud_streaming_ml.api.main as api_main
    importlib.reload(api_main)
    client = TestClient(api_main.app)
    assert client.get("/health").status_code == 200
    tx = generate_transaction(5, fraud_boost=2.0, seed=5); tx.pop("is_fraud", None)
    response = client.post("/score", json=tx)
    assert response.status_code == 200
    assert 0 <= response.json()["fraud_probability"] <= 1
