"""Point d'entrée du pipeline ETL du Bloc 1."""

from datetime import datetime, timezone

from config import SETTINGS

from src.extract import prepare_raw_zone
from src.load import load_warehouse, publish_interim_zone, publish_processed_zone
from src.transform import (
    build_interim_dataset,
    build_processed_dataset,
    build_quality_report,
    build_schema_report,
    read_raw_parquet,
    validate_processed_dataset,
    write_cleaning_rules,
    write_interim,
    write_processed,
)
from utils.logger import setup_logger
from utils.spark_session import create_spark_session


class BRFSSPipeline:
    """Pipeline simple organisé en trois étapes : Extract, Transform et Load."""

    def __init__(self) -> None:
        self.logger = setup_logger()

    def run(self) -> dict:
        started_at = datetime.now(timezone.utc)
        self.logger.info(
            "Démarrage du pipeline %s | téléchargement automatique | RAW -> INTERIM -> PROCESSED",
            SETTINGS.pipeline_version,
        )

        raw_result = prepare_raw_zone(self.logger)
        self.logger.info(
            "RAW prêt : %s lignes, %s colonnes, %s variables documentées",
            raw_result.source_row_count,
            raw_result.source_column_count,
            raw_result.codebook_variable_count,
        )

        spark = create_spark_session()
        try:
            raw_dataframe = read_raw_parquet(spark).cache()

            interim_dataframe = build_interim_dataset(raw_dataframe).cache()
            write_interim(interim_dataframe)
            publish_interim_zone(self.logger)
            self.logger.info("INTERIM alimenté")

            processed_dataframe = build_processed_dataset(interim_dataframe).cache()
            validate_processed_dataset(processed_dataframe)
            write_processed(processed_dataframe)
            write_cleaning_rules()

            report = build_quality_report(
                raw_dataframe,
                interim_dataframe,
                processed_dataframe,
                raw_result.codebook_variable_count,
                started_at,
            )
            schema_report = build_schema_report(processed_dataframe)
            publish_processed_zone(report, schema_report, self.logger)
            load_warehouse(processed_dataframe, report)

            self.logger.info("PROCESSED et PostgreSQL alimentés")
            self.logger.info("Pipeline terminé : %s", report)
            return report
        finally:
            spark.stop()


def main() -> None:
    BRFSSPipeline().run()


if __name__ == "__main__":
    main()
