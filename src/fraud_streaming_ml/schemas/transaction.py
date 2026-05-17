from __future__ import annotations
from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field, field_validator

class Transaction(BaseModel):
    transaction_id: str
    customer_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    amount: float = Field(..., ge=0)
    merchant_category: Literal["grocery","electronics","travel","restaurant","digital_goods","fuel","luxury","money_transfer","pharmacy","other"] = "other"
    merchant_country: str = Field(default="US", min_length=2, max_length=2)
    customer_country: str = Field(default="US", min_length=2, max_length=2)
    device_type: Literal["mobile","desktop","tablet","unknown"] = "unknown"
    payment_method: Literal["card","wallet","bank_transfer","virtual_card"] = "card"
    account_age_days: int = Field(default=365, ge=0)
    prior_transactions_24h: int = Field(default=1, ge=0)
    prior_declines_24h: int = Field(default=0, ge=0)
    avg_amount_30d: float = Field(default=75.0, ge=0)
    num_cards_last_30d: int = Field(default=1, ge=0)
    ip_risk_score: float = Field(default=0.1, ge=0, le=1)
    is_foreign_transaction: bool | None = None
    @field_validator("merchant_country", "customer_country")
    @classmethod
    def upper_country(cls, value: str) -> str:
        return value.upper()

class ScoreResponse(BaseModel):
    transaction_id: str
    customer_id: str
    fraud_probability: float
    risk_level: str
    decision: str
    recommended_action: str
    expected_loss_prevented: float
    top_reasons: list[str]
    model_version: str
    latency_ms: float

class FeedbackRequest(BaseModel):
    transaction_id: str
    actual_label: Literal[0, 1]
    analyst_note: str = ""

class FeedbackResponse(BaseModel):
    status: str
    transaction_id: str
