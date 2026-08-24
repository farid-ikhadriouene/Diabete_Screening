"""Étape Transform : construction des zones INTERIM et PROCESSED avec Spark."""

from datetime import datetime, timezone
from uuid import uuid4

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from config import SETTINGS
from src.variables import (
    BINARY_COLUMNS,
    CLEANING_RULES,
    CLEAN_SELECTED_COLUMNS,
    CONTINUOUS_COLUMNS,
    MISSING_CODES,
    ORDINAL_COLUMNS,
    RAW_SELECTED_COLUMNS,
    RAW_TO_CLEAN,
    TARGET,
    TARGET_RAW,
    UNKNOWN_CATEGORY,
    UNKNOWN_CONTINUOUS,
    VALID_RANGES,
    WEIGHT,
    YES_IS_1,
    YES_IS_2,
)


def read_raw_parquet(spark) -> DataFrame:
    return spark.read.parquet(str(SETTINGS.local_raw_parquet))


def build_interim_dataset(raw_dataframe: DataFrame) -> DataFrame:
    missing = sorted(set(RAW_SELECTED_COLUMNS) - set(raw_dataframe.columns))
    if missing:
        raise KeyError(f"Colonnes sélectionnées absentes du Parquet RAW : {missing}")
    return raw_dataframe.select(*RAW_SELECTED_COLUMNS)


def _replace_missing_codes(dataframe: DataFrame) -> DataFrame:
    data = dataframe
    for column, codes in MISSING_CODES.items():
        data = data.withColumn(
            column,
            F.when(F.col(column).isin(*sorted(codes)), F.lit(None)).otherwise(
                F.col(column)
            ),
        )
    return data


def _validate_ranges(dataframe: DataFrame) -> DataFrame:
    data = dataframe
    for column, (minimum, maximum) in VALID_RANGES.items():
        data = data.withColumn(
            column,
            F.when(F.col(column).between(minimum, maximum), F.col(column)),
        )
    return data


def _recode_binary_columns(dataframe: DataFrame) -> DataFrame:
    data = dataframe
    for column in YES_IS_1:
        data = data.withColumn(
            column,
            F.when(F.col(column) == 1, F.lit(1))
            .when(F.col(column) == 2, F.lit(0)),
        )

    for column in YES_IS_2:
        data = data.withColumn(
            column,
            F.when(F.col(column) == 1, F.lit(0))
            .when(F.col(column) == 2, F.lit(1)),
        )

    return data.withColumn(
        "sex",
        F.when(F.col("sex") == 1, F.lit(0))
        .when(F.col("sex") == 2, F.lit(1)),
    )


def _fill_unknown_values(dataframe: DataFrame) -> DataFrame:
    data = dataframe
    for column in CONTINUOUS_COLUMNS:
        data = data.withColumn(
            column,
            F.coalesce(F.col(column).cast("double"), F.lit(UNKNOWN_CONTINUOUS)),
        )
    for column in ORDINAL_COLUMNS | BINARY_COLUMNS:
        data = data.withColumn(
            column,
            F.coalesce(F.col(column).cast("integer"), F.lit(UNKNOWN_CATEGORY)),
        )
    return data


def build_processed_dataset(interim_dataframe: DataFrame) -> DataFrame:
    """Applique toutes les règles de nettoyage technique et fonctionnel."""
    data = interim_dataframe.dropDuplicates()

    data = data.where(F.col(TARGET_RAW).isin(1, 3))
    data = data.withColumn(
        TARGET,
        F.when(F.col(TARGET_RAW) == 1, F.lit(1)).otherwise(F.lit(0)),
    ).drop(TARGET_RAW)

    for raw_name, clean_name in RAW_TO_CLEAN.items():
        data = data.withColumnRenamed(raw_name, clean_name)

    for column in ("mental_health_days", "physical_health_days"):
        data = data.withColumn(
            column,
            F.when(F.col(column) == 88, F.lit(0)).otherwise(F.col(column)),
        )

    data = _replace_missing_codes(data)
    data = data.withColumn("bmi", F.col("bmi").cast("double") / F.lit(100.0))
    data = _validate_ranges(data)
    data = _recode_binary_columns(data)

    data = data.withColumn(WEIGHT, F.col(WEIGHT).cast("double"))
    data = data.where(F.col(WEIGHT) > 0)
    data = _fill_unknown_values(data)

    data = data.withColumn(TARGET, F.col(TARGET).cast("integer"))
    return data.select(*CLEAN_SELECTED_COLUMNS).dropDuplicates()


def validate_processed_dataset(processed_dataframe: DataFrame) -> None:
    missing = sorted(set(CLEAN_SELECTED_COLUMNS) - set(processed_dataframe.columns))
    if missing:
        raise ValueError(f"Colonnes manquantes dans PROCESSED : {missing}")

    null_counts = processed_dataframe.agg(
        *[
            F.sum(F.when(F.col(column).isNull(), 1).otherwise(0)).alias(column)
            for column in CLEAN_SELECTED_COLUMNS
        ]
    ).first().asDict()
    remaining_nulls = {name: value for name, value in null_counts.items() if value}
    if remaining_nulls:
        raise ValueError(f"Valeurs nulles restantes : {remaining_nulls}")

    if processed_dataframe.where(~F.col(TARGET).isin(0, 1)).limit(1).count():
        raise ValueError("La variable réponse doit contenir uniquement 0 ou 1.")
    if processed_dataframe.where(F.col(WEIGHT) <= 0).limit(1).count():
        raise ValueError("Le poids d'enquête doit être strictement positif.")


def write_interim(interim_dataframe: DataFrame) -> None:
    interim_dataframe.repartition(8).write.mode("overwrite").parquet(
        str(SETTINGS.local_interim_parquet)
    )


def write_processed(processed_dataframe: DataFrame) -> None:
    processed_dataframe.coalesce(4).write.mode("overwrite").parquet(
        str(SETTINGS.local_processed_parquet)
    )


def build_quality_report(
    raw_dataframe: DataFrame,
    interim_dataframe: DataFrame,
    processed_dataframe: DataFrame,
    codebook_variable_count: int,
    started_at: datetime,
) -> dict:
    raw_rows = raw_dataframe.count()
    interim_rows = interim_dataframe.count()
    processed_rows = processed_dataframe.count()

    null_values = processed_dataframe.agg(
        *[
            F.sum(F.when(F.col(column).isNull(), 1).otherwise(0)).alias(column)
            for column in processed_dataframe.columns
        ]
    ).first().asDict()

    return {
        "run_id": uuid4().hex,
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "spark_master": SETTINGS.spark_master,
        "spark_version": SETTINGS.spark_version,
        "java_major_version": SETTINGS.java_major_version,
        "raw_rows": int(raw_rows),
        "raw_columns": len(raw_dataframe.columns),
        "codebook_variables": int(codebook_variable_count),
        "selected_variables": len(RAW_SELECTED_COLUMNS),
        "interim_rows": int(interim_rows),
        "interim_columns": len(interim_dataframe.columns),
        "processed_rows": int(processed_rows),
        "processed_columns": len(processed_dataframe.columns),
        "rows_removed_by_cleaning_rules": int(interim_rows - processed_rows),
        "null_values": {key: int(value or 0) for key, value in null_values.items()},
        "status": "success",
    }


def build_schema_report(processed_dataframe: DataFrame) -> dict:
    return {
        "columns": [
            {
                "name": field.name,
                "type": field.dataType.simpleString(),
                "nullable": field.nullable,
            }
            for field in processed_dataframe.schema.fields
        ]
    }


def write_cleaning_rules() -> None:
    import csv

    SETTINGS.local_cleaning_rules.parent.mkdir(parents=True, exist_ok=True)
    with SETTINGS.local_cleaning_rules.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["scope", "rule"])
        writer.writerows(CLEANING_RULES)
