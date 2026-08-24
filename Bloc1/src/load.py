"""Étape Load : publication dans MinIO et chargement du Data Warehouse."""

from pathlib import Path

from config import SETTINGS
from utils.database import (
    register_pipeline_run,
    replace_selected_variables,
    write_dataframe,
)
from utils.io_utils import write_json
from utils.minio_client import MinIOStorage


def publish_interim_zone(logger) -> list[str]:
    storage = MinIOStorage(logger)
    storage.remove_prefix(SETTINGS.minio_bucket_interim, SETTINGS.interim_parquet_prefix)
    uploaded = storage.upload_directory(
        SETTINGS.local_interim_parquet,
        SETTINGS.minio_bucket_interim,
        SETTINGS.interim_parquet_prefix,
    )
    uploaded.append(
        storage.upload_file(
            SETTINGS.local_selected_variables,
            SETTINGS.minio_bucket_interim,
            SETTINGS.interim_variables_object,
        )
    )
    return uploaded


def publish_processed_zone(report: dict, schema_report: dict, logger) -> list[str]:
    write_json(report, SETTINGS.local_quality_report)
    write_json(schema_report, SETTINGS.local_schema_report)

    storage = MinIOStorage(logger)
    storage.remove_prefix(
        SETTINGS.minio_bucket_processed,
        SETTINGS.processed_parquet_prefix,
    )
    uploaded = storage.upload_directory(
        SETTINGS.local_processed_parquet,
        SETTINGS.minio_bucket_processed,
        SETTINGS.processed_parquet_prefix,
    )
    uploaded.extend(
        [
            storage.upload_file(
                SETTINGS.local_quality_report,
                SETTINGS.minio_bucket_processed,
                SETTINGS.processed_quality_object,
            ),
            storage.upload_file(
                SETTINGS.local_schema_report,
                SETTINGS.minio_bucket_processed,
                SETTINGS.processed_schema_object,
            ),
            storage.upload_file(
                SETTINGS.local_cleaning_rules,
                SETTINGS.minio_bucket_processed,
                SETTINGS.processed_cleaning_rules_object,
            ),
        ]
    )
    return uploaded


def load_warehouse(processed_dataframe, report: dict) -> None:
    write_dataframe(processed_dataframe, "screening_dataset")
    replace_selected_variables(Path(SETTINGS.local_selected_variables))
    register_pipeline_run(report)
