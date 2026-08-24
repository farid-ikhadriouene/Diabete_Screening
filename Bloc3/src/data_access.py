"""Récupération et validation du dataset produit par le Bloc 1."""

from pathlib import Path

import pandas as pd

from config import REQUIRED_COLUMNS, SETTINGS
from utils.minio_client import MinioStorage


def prepare_local_dataset() -> Path:
    destination = SETTINGS.local_dataset_dir
    parquet_files = list(destination.rglob("*.parquet")) if destination.exists() else []

    if SETTINGS.refresh_from_minio or not parquet_files:
        storage = MinioStorage(
            endpoint=SETTINGS.minio_endpoint,
            access_key=SETTINGS.minio_access_key,
            secret_key=SETTINGS.minio_secret_key,
            secure=SETTINGS.minio_secure,
        )
        storage.download_prefix(
            SETTINGS.minio_bucket_processed,
            SETTINGS.minio_dataset_prefix,
            destination,
        )
    return destination


def load_dataset() -> pd.DataFrame:
    path = prepare_local_dataset()
    dataframe = pd.read_parquet(path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(dataframe.columns))
    if missing:
        raise KeyError(f"Colonnes requises absentes du dataset : {missing}")

    dataframe = dataframe[REQUIRED_COLUMNS].copy()
    if SETTINGS.max_model_rows > 0 and len(dataframe) > SETTINGS.max_model_rows:
        dataframe = dataframe.sample(
            SETTINGS.max_model_rows, random_state=SETTINGS.random_seed
        )
    return dataframe.reset_index(drop=True)
