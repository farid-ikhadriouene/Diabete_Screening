"""Application FastAPI exposant les modèles et les avis médicaments du projet."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from src.model_loader import MODEL_MANAGER
from src.schemas import (
    DrugListResponse,
    DrugReviewRequest,
    DrugReviewResponse,
    DrugReviewSummaryResponse,
    ScreeningRequest,
    ScreeningResponse,
    SentimentRequest,
    SentimentResponse,
)
from src.services import (
    add_drug_review,
    drug_review_summary,
    list_drugs,
    predict_screening,
    predict_sentiment,
)

app = FastAPI(
    title="Diabetes Data Science API",
    description="Diabetes screening/orientation and drug-review sentiment analysis.",
    version="3.2.0",
)


@app.get("/")
def root() -> dict:
    return {
        "message": "ML & Deep Learning API is running",
        "docs": "/docs",
        "health": "/health",
        "models": "/models",
        "drugs": "/drugs",
        "add_review": "/reviews",
        "reviews_drugs": "/reviews/drugs",
    }


@app.get("/health")
def health() -> dict:
    status = MODEL_MANAGER.status()
    overall = (
        "healthy"
        if status.screening_available and status.sentiment_available
        else "degraded"
    )
    return {
        "status": overall,
        "screening_model_available": status.screening_available,
        "sentiment_model_available": status.sentiment_available,
    }


@app.get("/models")
def models() -> dict:
    screening_name = "screening_pipeline"
    if MODEL_MANAGER.screening_metadata:
        screening_name = MODEL_MANAGER.screening_metadata.get("model_name", screening_name)
    return {
        "screening": {
            "available": MODEL_MANAGER.status().screening_available,
            "model": screening_name,
        },
        "sentiment": {
            "available": MODEL_MANAGER.status().sentiment_available,
            "model": "tfidf_dense",
        },
    }


@app.get("/drugs", response_model=DrugListResponse)
def drugs() -> dict:
    try:
        values = list_drugs()
        return {"drugs": values, "count": len(values)}
    except (FileNotFoundError, ImportError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/reviews/drugs", response_model=DrugReviewSummaryResponse)
def reviews_drugs() -> dict:
    try:
        values = drug_review_summary()
        return {"reviews_drugs": values, "total_drugs": len(values)}
    except (FileNotFoundError, ImportError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/reviews", response_model=DrugReviewResponse)
def create_review(payload: DrugReviewRequest) -> dict:
    try:
        return add_drug_review(payload, MODEL_MANAGER)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/screening/predict", response_model=ScreeningResponse)
def screening_predict(payload: ScreeningRequest) -> dict:
    try:
        return predict_screening(payload, MODEL_MANAGER)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/sentiment/predict", response_model=SentimentResponse)
def sentiment_predict(payload: SentimentRequest) -> dict:
    try:
        return predict_sentiment(payload, MODEL_MANAGER)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
