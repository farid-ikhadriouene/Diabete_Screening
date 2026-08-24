"""Enregistrement simple des modèles finaux dans MLflow."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow

from config import (
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    SCREENING_METADATA_PATH,
    SCREENING_MODEL_NAME,
    SCREENING_MODEL_PATH,
    SENTIMENT_METADATA_PATH,
    SENTIMENT_MODEL_NAME,
    SENTIMENT_MODEL_PATH,
    SENTIMENT_VECTORIZER_PATH,
)
from utils.logger import get_logger

LOGGER = get_logger(__name__)


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _numeric_metrics(data: dict, prefix: str = "") -> dict[str, float]:
    """Extrait les valeurs numériques d'un dictionnaire imbriqué."""
    output: dict[str, float] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            output[name] = float(value)
        elif isinstance(value, dict):
            output.update(_numeric_metrics(value, prefix=f"{name}_"))
    return output


def register_screening() -> str | None:
    """Journalise et enregistre le modèle de screening du Bloc 3."""
    if not SCREENING_MODEL_PATH.exists() or not SCREENING_METADATA_PATH.exists():
        LOGGER.warning("Modèle Bloc 3 absent : enregistrement screening ignoré")
        return None

    metadata = _read_json(SCREENING_METADATA_PATH)
    model = joblib.load(SCREENING_MODEL_PATH)

    with mlflow.start_run(run_name="bloc3-screening") as run:
        mlflow.set_tags({
            "source_bloc": "3",
            "use_case": "screening_orientation",
            "medical_diagnosis": "false",
        })
        mlflow.log_param("model_name", metadata.get("model_name", "screening_pipeline"))
        mlflow.log_param("feature_count", len(metadata.get("features", [])))
        mlflow.log_param("threshold", metadata.get("threshold", 0.5))
        for name, value in _numeric_metrics(metadata.get("test_metrics", {})).items():
            mlflow.log_metric(f"test_{name}", value)
        mlflow.log_artifact(str(SCREENING_METADATA_PATH), artifact_path="metadata")
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=SCREENING_MODEL_NAME,
        )
        return run.info.run_id


def register_sentiment() -> str | None:
    """Journalise et enregistre le modèle de sentiment du Bloc 4."""
    required = [SENTIMENT_MODEL_PATH, SENTIMENT_VECTORIZER_PATH, SENTIMENT_METADATA_PATH]
    if not all(path.exists() for path in required):
        LOGGER.warning("Artefacts Bloc 4 absents : enregistrement sentiment ignoré")
        return None

    import tensorflow as tf

    metadata = _read_json(SENTIMENT_METADATA_PATH)
    model = tf.keras.models.load_model(str(SENTIMENT_MODEL_PATH), compile=False)

    with mlflow.start_run(run_name="bloc4-sentiment") as run:
        mlflow.set_tags({
            "source_bloc": "4",
            "use_case": "drug_review_sentiment",
            "clinical_efficacy_measure": "false",
        })
        mlflow.log_param("model_type", "tfidf_dense")
        for name, value in _numeric_metrics(metadata.get("test_metrics", {})).items():
            mlflow.log_metric(f"test_{name}", value)
        mlflow.log_artifact(str(SENTIMENT_VECTORIZER_PATH), artifact_path="preprocessing")
        mlflow.log_artifact(str(SENTIMENT_METADATA_PATH), artifact_path="metadata")
        mlflow.tensorflow.log_model(
            model,
            artifact_path="model",
            registered_model_name=SENTIMENT_MODEL_NAME,
        )
        return run.info.run_id


def main() -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    print({
        "screening_run_id": register_screening(),
        "sentiment_run_id": register_sentiment(),
    })


if __name__ == "__main__":
    main()
