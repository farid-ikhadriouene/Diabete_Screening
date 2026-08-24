"""Chargement contrôlé des modèles produits par les Blocs 3 et 4."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib

from config import (
    SCREENING_METADATA_PATH,
    SCREENING_MODEL_PATH,
    SENTIMENT_METADATA_PATH,
    SENTIMENT_MODEL_PATH,
    SENTIMENT_VECTORIZER_PATH,
)
from utils.logger import get_logger

LOGGER = get_logger(__name__)


@dataclass
class ModelStatus:
    screening_available: bool
    sentiment_available: bool


class ModelManager:
    def __init__(self) -> None:
        self.screening_model = None
        self.screening_metadata: dict = {}
        self.sentiment_model = None
        self.sentiment_vectorizer = None
        self.sentiment_metadata: dict = {}

    @staticmethod
    def _read_json(path: Path) -> dict:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def load_screening(self):
        if self.screening_model is not None:
            return self.screening_model
        if not SCREENING_MODEL_PATH.exists() or not SCREENING_METADATA_PATH.exists():
            raise FileNotFoundError(
                "Les artefacts du Bloc 3 sont absents. Exécuter le Bloc 3 pour produire "
                "screening_pipeline.joblib et screening_metadata.json."
            )
        self.screening_model = joblib.load(SCREENING_MODEL_PATH)
        self.screening_metadata = self._read_json(SCREENING_METADATA_PATH)
        LOGGER.info("Modèle de screening chargé")
        return self.screening_model

    def load_sentiment(self):
        if self.sentiment_model is not None:
            return self.sentiment_model

        required = [SENTIMENT_MODEL_PATH, SENTIMENT_VECTORIZER_PATH, SENTIMENT_METADATA_PATH]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Les artefacts du Bloc 4 sont absents : " + ", ".join(missing)
            )

        import tensorflow as tf

        self.sentiment_model = tf.keras.models.load_model(str(SENTIMENT_MODEL_PATH), compile=False)
        self.sentiment_vectorizer = joblib.load(SENTIMENT_VECTORIZER_PATH)
        self.sentiment_metadata = self._read_json(SENTIMENT_METADATA_PATH)
        LOGGER.info("Modèle de sentiment chargé : TF-IDF + Dense")
        return self.sentiment_model

    def status(self) -> ModelStatus:
        screening_ready = SCREENING_MODEL_PATH.exists() and SCREENING_METADATA_PATH.exists()
        sentiment_ready = all(
            path.exists()
            for path in (SENTIMENT_MODEL_PATH, SENTIMENT_VECTORIZER_PATH, SENTIMENT_METADATA_PATH)
        )
        return ModelStatus(screening_ready, sentiment_ready)

    def reload(self) -> None:
        self.screening_model = None
        self.screening_metadata = {}
        self.sentiment_model = None
        self.sentiment_vectorizer = None
        self.sentiment_metadata = {}


MODEL_MANAGER = ModelManager()
