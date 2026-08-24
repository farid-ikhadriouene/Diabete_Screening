"""Agrégations simples exécutées sur le cluster Spark."""

from datetime import datetime, timezone
import time

import pandas as pd
from pyspark.sql import functions as F

from config import CONTINUOUS_COLUMNS, SETTINGS, TARGET, WEIGHT
from utils.io_utils import save_dataframe, save_json


def _analysis_view(dataframe):
    """Remplace les codes -1 des variables continues par des valeurs nulles."""
    result = dataframe
    for column in CONTINUOUS_COLUMNS:
        result = result.withColumn(
            column,
            F.when(F.col(column) == -1.0, F.lit(None)).otherwise(F.col(column)),
        )
    return result


def run_spark_analysis(spark, dataset_path) -> dict:
    """Réalise avec Spark des comptages et des moyennes faciles à interpréter."""
    started = time.perf_counter()

    dataframe = spark.read.parquet(str(dataset_path))
    dataframe = dataframe.repartition(SETTINGS.spark_shuffle_partitions).cache()
    row_count = dataframe.count()
    partition_count = dataframe.rdd.getNumPartitions()
    analysis = _analysis_view(dataframe)

    continuous_rows = []
    for column in CONTINUOUS_COLUMNS:
        row = analysis.agg(
            F.count(column).alias("count"),
            F.avg(column).alias("mean"),
            F.stddev(column).alias("std"),
            F.min(column).alias("min"),
            F.max(column).alias("max"),
        ).first()
        continuous_rows.append({
            "variable": column,
            "count": int(row["count"]),
            "mean": float(row["mean"]),
            "std": float(row["std"]),
            "min": float(row["min"]),
            "max": float(row["max"]),
        })
    continuous = pd.DataFrame(continuous_rows)

    target_distribution = (
        analysis.groupBy(TARGET)
        .agg(
            F.count("*").alias("count"),
            F.sum(WEIGHT).alias("weighted_count"),
        )
        .orderBy(TARGET)
        .toPandas()
    )
    target_distribution["percentage"] = (
        target_distribution["count"] / target_distribution["count"].sum() * 100
    )
    target_distribution["weighted_percentage"] = (
        target_distribution["weighted_count"]
        / target_distribution["weighted_count"].sum()
        * 100
    )

    age_distribution = (
        analysis.groupBy("age_group", TARGET)
        .agg(F.count("*").alias("count"))
        .orderBy("age_group", TARGET)
        .toPandas()
    )

    save_dataframe(continuous, SETTINGS.tables_dir / "spark_continuous_summary.csv")
    save_dataframe(
        target_distribution,
        SETTINGS.tables_dir / "spark_target_distribution.csv",
    )
    save_dataframe(age_distribution, SETTINGS.tables_dir / "spark_age_distribution.csv")

    metrics = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "spark_master": SETTINGS.spark_master,
        "spark_version": spark.version,
        "rows": int(row_count),
        "partitions": int(partition_count),
        "shuffle_partitions": SETTINGS.spark_shuffle_partitions,
        "duration_seconds": round(time.perf_counter() - started, 3),
    }
    save_json(metrics, SETTINGS.tables_dir / "spark_execution_metrics.json")

    dataframe.unpersist()
    return metrics
