"""Chargement du dataset et des métadonnées dans PostgreSQL."""

from datetime import datetime
from pathlib import Path
import csv

import psycopg

from config import SETTINGS


def write_dataframe(dataframe, table_name: str) -> None:
    (
        dataframe.write
        .format("jdbc")
        .option("url", SETTINGS.postgres_jdbc_url)
        .option("dbtable", f"screening.{table_name}")
        .option("user", SETTINGS.postgres_user)
        .option("password", SETTINGS.postgres_password)
        .option("driver", "org.postgresql.Driver")
        .mode("overwrite")
        .save()
    )


def replace_selected_variables(csv_path: Path) -> None:
    query = """
        INSERT INTO screening.selected_variables (
            variable, clean_name, data_type, role, label
        ) VALUES (%s, %s, %s, %s, %s)
    """
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    values = [
        (
            row.get("variable", ""),
            row.get("clean_name", ""),
            row.get("data_type", ""),
            row.get("role", ""),
            row.get("label", ""),
        )
        for row in rows
    ]

    with psycopg.connect(SETTINGS.postgres_dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute("TRUNCATE TABLE screening.selected_variables")
            cursor.executemany(query, values)
        connection.commit()


def register_pipeline_run(report: dict) -> None:
    query = """
        INSERT INTO screening.pipeline_runs (
            run_id, started_at, finished_at,
            raw_rows, raw_columns, codebook_variables, selected_variables,
            interim_rows, interim_columns,
            processed_rows, processed_columns,
            rows_removed_by_cleaning_rules, status
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (run_id) DO UPDATE SET
            finished_at = EXCLUDED.finished_at,
            processed_rows = EXCLUDED.processed_rows,
            rows_removed_by_cleaning_rules = EXCLUDED.rows_removed_by_cleaning_rules,
            status = EXCLUDED.status;
    """
    values = (
        report["run_id"],
        datetime.fromisoformat(report["started_at"]),
        datetime.fromisoformat(report["finished_at"]),
        report["raw_rows"],
        report["raw_columns"],
        report["codebook_variables"],
        report["selected_variables"],
        report["interim_rows"],
        report["interim_columns"],
        report["processed_rows"],
        report["processed_columns"],
        report["rows_removed_by_cleaning_rules"],
        report["status"],
    )
    with psycopg.connect(SETTINGS.postgres_dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, values)
        connection.commit()
