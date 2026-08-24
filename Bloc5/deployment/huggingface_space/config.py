"""Configuration minimale du déploiement Hugging Face Spaces."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
LOG_DIR = ROOT_DIR / "logs"
DATA_DIR = ROOT_DIR / "data"

SCREENING_MODEL_PATH = MODEL_DIR / "screening_pipeline.joblib"
SCREENING_METADATA_PATH = MODEL_DIR / "screening_metadata.json"
SENTIMENT_MODEL_PATH = MODEL_DIR / "tfidf_dense.keras"
SENTIMENT_VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
SENTIMENT_METADATA_PATH = MODEL_DIR / "sentiment_metadata.json"
DRUG_REVIEWS_SOURCE_PATH = DATA_DIR / "diabetes_reviews.parquet"
DRUG_REVIEWS_STORE_PATH = DATA_DIR / "reviews_drugs.csv"
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

SCREENING_FEATURES = [
    "bmi", "mental_health_days", "physical_health_days", "general_health",
    "age_group", "education", "income", "sex", "medical_cost_barrier",
    "current_smoker", "physical_inactivity", "high_blood_pressure",
    "high_cholesterol", "heavy_drinking",
]
