import pandas as pd
import pandera as pa
from pandera.typing import Series


class TransactionSchema(pa.DataFrameModel):
    """Strict data contract for raw financial transactions."""

    transaction_id: Series[str] = pa.Field(unique=True, nullable=False)
    user_id: Series[str] = pa.Field(nullable=False)
    timestamp: Series[pd.Timestamp] = pa.Field(nullable=False)
    amount: Series[float] = pa.Field(gt=0.0, le=1_000_000.0, nullable=False)
    merchant_category: Series[str] = pa.Field(
        isin=[
            "grocery",
            "electronics",
            "travel",
            "dining",
            "crypto_exchange",
            "luxury",
            "utilities",
        ],
        nullable=False,
    )
    card_type: Series[str] = pa.Field(isin=["debit", "credit", "virtual"], nullable=False)
    device_trust_score: Series[float] = pa.Field(ge=0.0, le=1.0, nullable=False)
    ip_country_match: Series[int] = pa.Field(isin=[0, 1], nullable=False)
    distance_from_home_km: Series[float] = pa.Field(ge=0.0, nullable=False)
    is_fraud: Series[int] = pa.Field(isin=[0, 1], nullable=False)

    class Config:
        strict = True
        coerce = True
