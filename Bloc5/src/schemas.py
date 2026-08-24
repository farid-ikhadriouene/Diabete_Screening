"""Schémas Pydantic de l'API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ScreeningRequest(BaseModel):
    bmi: float = Field(..., ge=10, le=80)
    mental_health_days: float = Field(..., ge=-1, le=30)
    physical_health_days: float = Field(..., ge=-1, le=30)
    general_health: float = Field(..., ge=-1, le=5)
    age_group: float = Field(..., ge=-1, le=13)
    education: float = Field(..., ge=-1, le=6)
    income: float = Field(..., ge=-1, le=11)
    sex: int = Field(..., ge=-1, le=1)
    medical_cost_barrier: int = Field(..., ge=-1, le=1)
    current_smoker: int = Field(..., ge=-1, le=1)
    physical_inactivity: int = Field(..., ge=-1, le=1)
    high_blood_pressure: int = Field(..., ge=-1, le=1)
    high_cholesterol: int = Field(..., ge=-1, le=1)
    heavy_drinking: int = Field(..., ge=-1, le=1)


class ScreeningResponse(BaseModel):
    risk_score: float
    operational_threshold: float
    risk_level: str
    screening_orientation: bool
    recommendation: str
    model_name: str
    disclaimer: str


class SentimentRequest(BaseModel):
    review: str = Field(..., min_length=10, max_length=5000)


class SentimentResponse(BaseModel):
    sentiment: str
    positive_probability: float
    model_name: str
    disclaimer: str


class DrugReviewRequest(BaseModel):
    drug_name: str = Field(..., min_length=1, max_length=200)
    review: str = Field(..., min_length=10, max_length=5000)


class DrugReviewResponse(BaseModel):
    drug_name: str
    sentiment: str
    positive_probability: float
    model_name: str
    disclaimer: str


class DrugListResponse(BaseModel):
    drugs: list[str]
    count: int


class DrugReviewSummary(BaseModel):
    drug_name: str
    positive_reviews: int
    negative_reviews: int
    total_reviews: int


class DrugReviewSummaryResponse(BaseModel):
    reviews_drugs: list[DrugReviewSummary]
    total_drugs: int
