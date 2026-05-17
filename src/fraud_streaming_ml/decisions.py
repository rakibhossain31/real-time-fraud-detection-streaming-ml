from __future__ import annotations
from dataclasses import dataclass
from .config import Settings, get_settings

@dataclass(frozen=True)
class FraudDecision:
    risk_level: str
    decision: str
    recommended_action: str
    expected_loss_prevented: float

def make_decision(fraud_probability: float, amount: float, settings: Settings | None = None) -> FraudDecision:
    s = settings or get_settings()
    expected_loss = fraud_probability * (amount + s.chargeback_fee)
    if fraud_probability >= s.high_threshold:
        return FraudDecision("critical", "block_and_review", "Block transaction and send to fraud analyst queue", round(max(expected_loss - s.manual_review_cost, 0), 2))
    if fraud_probability >= s.medium_threshold:
        return FraudDecision("high", "manual_review", "Hold transaction for manual review before approval", round(max(expected_loss - s.manual_review_cost, 0), 2))
    if fraud_probability >= s.low_threshold:
        return FraudDecision("medium", "step_up_authentication", "Ask for OTP, biometric, or additional verification", round(max(expected_loss - s.step_up_auth_cost, 0), 2))
    return FraudDecision("low", "approve", "Approve transaction normally", 0.0)
