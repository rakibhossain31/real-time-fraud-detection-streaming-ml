from fraud_streaming_ml.transaction_generator import generate_transactions
from fraud_streaming_ml.features import build_features, MODEL_FEATURES

def test_generator_creates_expected_columns():
    df = generate_transactions(50, seed=123)
    assert len(df) == 50
    assert "is_fraud" in df.columns
    assert df["amount"].ge(0).all()

def test_feature_builder_returns_model_features():
    df = generate_transactions(10, seed=44).drop(columns=["is_fraud"])
    features = build_features(df)
    assert list(features.columns) == MODEL_FEATURES
    assert features.isna().sum().sum() == 0
