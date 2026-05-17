from fraud_streaming_ml.training.train import train_model
from fraud_streaming_ml.inference import FraudScorer
from fraud_streaming_ml.transaction_generator import generate_transaction

def test_training_creates_model_and_scorer_works(tmp_path):
    model_path = tmp_path / "fraud_model.joblib"; metadata_path = tmp_path / "metadata.json"; reference_path = tmp_path / "reference.csv"
    metadata = train_model(rows=300, output_model=model_path, metadata_path=metadata_path, reference_path=reference_path)
    assert model_path.exists() and metadata_path.exists() and reference_path.exists()
    assert metadata["metrics"]["threshold"] > 0
    scorer = FraudScorer(model_path); transaction = generate_transaction(100, fraud_boost=2.0, seed=101); transaction.pop("is_fraud", None)
    result = scorer.score_one(transaction)
    assert 0 <= result["fraud_probability"] <= 1
    assert result["decision"] in {"approve", "step_up_authentication", "manual_review", "block_and_review"}
    assert result["top_reasons"]
