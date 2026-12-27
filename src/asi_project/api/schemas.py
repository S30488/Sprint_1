"""Schematy Pydantic żądań i odpowiedzi API."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Dane pojedynczego klienta do predykcji odejścia (Churn)."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    call_failure: float = Field(..., alias="Call Failure")
    subscription_length: float = Field(..., alias="Subscription Length")
    charge_amount: float = Field(..., alias="Charge Amount")
    seconds_of_use: float = Field(..., alias="Seconds of Use")
    frequency_of_use: float = Field(..., alias="Frequency of use")
    frequency_of_sms: float = Field(..., alias="Frequency of SMS")
    distinct_called_numbers: float = Field(..., alias="Distinct Called Numbers")
    age_group: float = Field(..., alias="Age Group")
    age: float = Field(..., alias="Age")
    complains: float = Field(..., alias="Complains")
    tariff_plan: float = Field(..., alias="Tariff Plan")
    status: float = Field(..., alias="Status")

    def to_feature_dict(self) -> dict[str, Any]:
        """Zwraca słownik z oryginalnymi nazwami kolumn (ze spacjami)."""
        return self.model_dump(by_alias=True)


class PredictResponse(BaseModel):
    """Odpowiedź endpointu /predict."""

    prediction: int
    probability: float
    model_version: str


class HealthResponse(BaseModel):
    """Odpowiedź endpointu /healthz."""

    status: str
    model_version: str
    persistence: str
