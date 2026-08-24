"""Services de prédiction et de gestion des avis utilisés par FastAPI."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DRUG_REVIEWS_SOURCE_PATH,
    DRUG_REVIEWS_STORE_PATH,
    SCREENING_FEATURES,
)
from src.model_loader import ModelManager
from src.schemas import DrugReviewRequest, ScreeningRequest, SentimentRequest
from utils.text import clean_text


SCREENING_DISCLAIMER = (
    "Screening and orientation score. It is not a medical diagnosis."
)
SENTIMENT_DISCLAIMER = (
    "The result reflects sentiment expressed in a user review. "
    "It does not measure a drug's clinical effectiveness and is not a therapeutic recommendation."
)
ADDED_REVIEW_COLUMNS = [
    "created_at",
    "drug_name",
    "review",
    "sentiment",
    "positive_probability",
]


def _risk_level(score: float, threshold: float) -> str:
    if score >= threshold:
        return "high"
    if score >= threshold * 0.75:
        return "intermediate"
    return "low"


def predict_screening(payload: ScreeningRequest, manager: ModelManager) -> dict:
    model = manager.load_screening()
    row = payload.model_dump()
    dataframe = pd.DataFrame(
        [[row[name] for name in SCREENING_FEATURES]],
        columns=SCREENING_FEATURES,
    )
    score = float(model.predict_proba(dataframe)[0, 1])
    threshold = float(manager.screening_metadata.get("threshold", 0.5))
    orientation = score >= threshold

    if orientation:
        recommendation = (
            "Priority profile: consider orientation to a healthcare professional "
            "to assess whether clinical diabetes screening is appropriate."
        )
    else:
        recommendation = (
            "No priority orientation according to this model. "
            "This result does not replace professional medical advice."
        )

    return {
        "risk_score": round(score, 4),
        "operational_threshold": round(threshold, 4),
        "risk_level": _risk_level(score, threshold),
        "screening_orientation": bool(orientation),
        "recommendation": recommendation,
        "model_name": str(manager.screening_metadata.get("model_name", "screening_pipeline")),
        "disclaimer": SCREENING_DISCLAIMER,
    }


def predict_sentiment(payload: SentimentRequest, manager: ModelManager) -> dict:
    model = manager.load_sentiment()
    cleaned = clean_text(payload.review)
    if len(cleaned) < 10:
        raise ValueError("The cleaned review must contain at least 10 characters.")

    x_input = manager.sentiment_vectorizer.transform([cleaned]).toarray().astype("float32")
    positive_probability = float(
        np.asarray(model.predict(x_input, verbose=0)).reshape(-1)[0]
    )
    sentiment = "positive" if positive_probability >= 0.5 else "negative"

    return {
        "sentiment": sentiment,
        "positive_probability": round(positive_probability, 4),
        "model_name": "tfidf_dense",
        "disclaimer": SENTIMENT_DISCLAIMER,
    }


def _read_reviews_source(source_path: Path) -> pd.DataFrame:
    """Charge uniquement les colonnes nécessaires au catalogue des médicaments."""
    source_path = Path(source_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Drug review source not found: {source_path}")

    if source_path.suffix.lower() == ".csv":
        dataframe = pd.read_csv(source_path, usecols=["drugName", "sentiment"])
    else:
        dataframe = pd.read_parquet(source_path, columns=["drugName", "sentiment"])

    dataframe = dataframe.dropna(subset=["drugName", "sentiment"]).copy()
    dataframe["drugName"] = dataframe["drugName"].astype(str).str.strip()
    dataframe["sentiment"] = pd.to_numeric(dataframe["sentiment"], errors="coerce")
    dataframe = dataframe.dropna(subset=["sentiment"])
    dataframe = dataframe[dataframe["drugName"].str.len() > 0].copy()
    dataframe["sentiment"] = dataframe["sentiment"].astype(int)
    return dataframe


def _read_added_reviews(store_path: Path) -> pd.DataFrame:
    store_path = Path(store_path)
    if not store_path.exists() or store_path.stat().st_size == 0:
        return pd.DataFrame(columns=ADDED_REVIEW_COLUMNS)

    dataframe = pd.read_csv(store_path)
    for column in ADDED_REVIEW_COLUMNS:
        if column not in dataframe.columns:
            dataframe[column] = pd.Series(dtype="object")
    return dataframe[ADDED_REVIEW_COLUMNS].copy()


def list_drugs(
    source_path: Path = DRUG_REVIEWS_SOURCE_PATH,
    store_path: Path = DRUG_REVIEWS_STORE_PATH,
) -> list[str]:
    base = _read_reviews_source(source_path)
    drugs = set(base["drugName"].dropna().astype(str).str.strip())

    added = _read_added_reviews(store_path)
    if not added.empty:
        drugs.update(added["drug_name"].dropna().astype(str).str.strip())

    return sorted((drug for drug in drugs if drug), key=str.casefold)


def add_drug_review(
    payload: DrugReviewRequest,
    manager: ModelManager,
    source_path: Path = DRUG_REVIEWS_SOURCE_PATH,
    store_path: Path = DRUG_REVIEWS_STORE_PATH,
) -> dict:
    available = list_drugs(source_path=source_path, store_path=store_path)
    by_lower = {drug.casefold(): drug for drug in available}
    requested = payload.drug_name.strip()
    canonical_name = by_lower.get(requested.casefold())
    if canonical_name is None:
        raise ValueError("The selected drug is not present in the available drug list.")

    sentiment_result = predict_sentiment(
        SentimentRequest(review=payload.review),
        manager,
    )

    store_path = Path(store_path)
    store_path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "drug_name": canonical_name,
                "review": payload.review.strip(),
                "sentiment": sentiment_result["sentiment"],
                "positive_probability": sentiment_result["positive_probability"],
            }
        ],
        columns=ADDED_REVIEW_COLUMNS,
    )
    write_header = not store_path.exists() or store_path.stat().st_size == 0
    row.to_csv(store_path, mode="a", header=write_header, index=False)

    return {
        "drug_name": canonical_name,
        **sentiment_result,
    }


def _base_summary(source_path: Path) -> pd.DataFrame:
    base = _read_reviews_source(source_path)
    base["positive_reviews"] = (base["sentiment"] == 1).astype(int)
    base["negative_reviews"] = (base["sentiment"] == 0).astype(int)
    summary = (
        base.groupby("drugName", as_index=False)[["positive_reviews", "negative_reviews"]]
        .sum()
        .rename(columns={"drugName": "drug_name"})
    )
    return summary


def _added_summary(store_path: Path) -> pd.DataFrame:
    added = _read_added_reviews(store_path)
    if added.empty:
        return pd.DataFrame(columns=["drug_name", "positive_reviews", "negative_reviews"])

    added["drug_name"] = added["drug_name"].astype(str).str.strip()
    added["positive_reviews"] = (added["sentiment"] == "positive").astype(int)
    added["negative_reviews"] = (added["sentiment"] == "negative").astype(int)
    return (
        added.groupby("drug_name", as_index=False)[["positive_reviews", "negative_reviews"]]
        .sum()
    )


def drug_review_summary(
    source_path: Path = DRUG_REVIEWS_SOURCE_PATH,
    store_path: Path = DRUG_REVIEWS_STORE_PATH,
) -> list[dict]:
    base = _base_summary(source_path)
    added = _added_summary(store_path)

    if added.empty:
        summary = base.copy()
    else:
        summary = base.merge(
            added,
            on="drug_name",
            how="outer",
            suffixes=("_base", "_added"),
        ).fillna(0)
        for sentiment in ("positive_reviews", "negative_reviews"):
            base_col = f"{sentiment}_base"
            added_col = f"{sentiment}_added"
            summary[sentiment] = (
                summary[base_col].astype(int) + summary[added_col].astype(int)
            )

    summary["positive_reviews"] = summary["positive_reviews"].astype(int)
    summary["negative_reviews"] = summary["negative_reviews"].astype(int)
    summary["total_reviews"] = summary["positive_reviews"] + summary["negative_reviews"]
    summary = summary[
        ["drug_name", "positive_reviews", "negative_reviews", "total_reviews"]
    ].sort_values(
        "drug_name",
        key=lambda series: series.astype(str).str.casefold(),
    )

    return [
        {
            "drug_name": str(row.drug_name),
            "positive_reviews": int(row.positive_reviews),
            "negative_reviews": int(row.negative_reviews),
            "total_reviews": int(row.total_reviews),
        }
        for row in summary.itertuples(index=False)
    ]
