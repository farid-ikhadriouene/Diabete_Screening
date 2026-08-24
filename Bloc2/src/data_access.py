"""Chargement et validation du dataset issu du Bloc 1."""

from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    ANALYSIS_COLUMNS,
    BINARY_COLUMNS,
    CONTINUOUS_COLUMNS,
    ORDINAL_COLUMNS,
    SETTINGS,
)
from utils.minio_client import MinIOStorage


def get_dataset_path(logger=None) -> Path:
    if SETTINGS.data_source.lower() == "minio":
        storage = MinIOStorage(logger=logger)
        return storage.download_prefix(
            SETTINGS.minio_bucket_processed,
            SETTINGS.minio_dataset_prefix,
            SETTINGS.local_dataset_dir,
            refresh=SETTINGS.refresh_from_minio,
        )

    if not SETTINGS.local_dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset local absent : {SETTINGS.local_dataset_dir}"
        )
    return SETTINGS.local_dataset_dir


def load_pandas_dataset(dataset_path: Path) -> pd.DataFrame:
    if dataset_path.is_file() and dataset_path.suffix.lower() == ".csv":
        dataframe = pd.read_csv(dataset_path)
    else:
        dataframe = pd.read_parquet(dataset_path)
    validate_dataset(dataframe)
    return dataframe[ANALYSIS_COLUMNS].copy()


def validate_dataset(dataframe: pd.DataFrame) -> None:
    missing = sorted(set(ANALYSIS_COLUMNS) - set(dataframe.columns))
    if missing:
        raise ValueError(f"Colonnes absentes du dataset PROCESSED : {missing}")
    if not dataframe["diabetes_reported"].isin([0, 1]).all():
        raise ValueError("La cible doit contenir uniquement 0 et 1.")
    if (dataframe["survey_weight"] <= 0).any():
        raise ValueError("Les poids d'enquête doivent être strictement positifs.")


def prepare_analysis_view(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Crée une vue analytique sans modifier le dataset PROCESSED."""
    analysis = dataframe.copy()
    for column in CONTINUOUS_COLUMNS:
        analysis[column] = analysis[column].replace(-1.0, np.nan)
    for column in ORDINAL_COLUMNS + BINARY_COLUMNS:
        analysis[column] = analysis[column].replace(-1, np.nan)
    return analysis
