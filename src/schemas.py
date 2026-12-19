"""Request and response contracts for the contract document classification API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TextInput(BaseModel):
    text: str = Field(min_length=1, max_length=12_000)


class BatchTextRequest(BaseModel):
    texts: list[TextInput] = Field(min_length=1, max_length=16)


class DriverItem(BaseModel):
    feature: str
    group: str
    importance: float


class TokenCue(BaseModel):
    token: str
    weight: float
    direction: str


class PredictionResponse(BaseModel):
    code: str
    document: str
    confidence: float
    confidence_band: str
    probabilities: dict[str, float]
    profile_flags: list[str]
    text_stats: dict
    top_drivers: list[DriverItem]
    top_tokens: list[TokenCue]


class BatchTextResponse(BaseModel):
    predictions: list[PredictionResponse]


class ModelInfoResponse(BaseModel):
    best_model: str
    metrics: dict
    group_importance: list[dict]
    feature_importance: list[dict]
    examples: list[dict]
    documents: dict[str, str]
    trained_at: str
