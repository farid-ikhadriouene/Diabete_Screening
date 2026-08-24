"""Création d'une session Spark connectée au cluster Docker."""

import socket
import time
from urllib.parse import urlparse

from pyspark.sql import SparkSession

from config import SETTINGS


def _wait_for_master(attempts: int = 30, delay: int = 2) -> None:
    parsed = urlparse(SETTINGS.spark_master)
    host = parsed.hostname or "spark-master"
    port = parsed.port or 7077
    last_error = None
    for _ in range(attempts):
        try:
            with socket.create_connection((host, port), timeout=2):
                return
        except OSError as error:
            last_error = error
            time.sleep(delay)
    raise ConnectionError(f"Spark Master indisponible : {last_error}")


def create_spark_session(app_name: str = "bloc2_analyse_brfss") -> SparkSession:
    _wait_for_master()
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master(SETTINGS.spark_master)
        .config("spark.driver.host", SETTINGS.spark_driver_host)
        .config("spark.driver.bindAddress", "0.0.0.0")
        .config("spark.driver.port", str(SETTINGS.spark_driver_port))
        .config("spark.blockManager.port", str(SETTINGS.spark_block_manager_port))
        .config("spark.driver.memory", SETTINGS.spark_driver_memory)
        .config("spark.executor.memory", SETTINGS.spark_executor_memory)
        .config("spark.sql.shuffle.partitions", str(SETTINGS.spark_shuffle_partitions))
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    java_version = str(
        spark.sparkContext._jvm.java.lang.System.getProperty("java.version")
    )
    if spark.version != SETTINGS.spark_version:
        spark.stop()
        raise RuntimeError(
            f"Spark détecté : {spark.version}; attendu : {SETTINGS.spark_version}."
        )
    if java_version.split(".")[0] != SETTINGS.java_major_version:
        spark.stop()
        raise RuntimeError(
            f"Java détecté : {java_version}; version majeure attendue : "
            f"{SETTINGS.java_major_version}."
        )
    return spark
