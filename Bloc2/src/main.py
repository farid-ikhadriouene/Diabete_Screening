"""Point d'entrée du Bloc 2."""

from datetime import datetime, timezone

from config import SETTINGS
from src.data_access import get_dataset_path, load_pandas_dataset, prepare_analysis_view
from src.descriptive import run_descriptive
from src.distributed import run_spark_analysis
from src.inferential import run_inferential
from src.multivariate import run_multivariate
from src.report import build_report
from src.visualization import run_visualizations
from utils.io_utils import ensure_directories, save_json
from utils.logger import get_logger
from utils.spark_session import create_spark_session


def run_analysis() -> None:
    ensure_directories(
        SETTINGS.input_dir,
        SETTINGS.tables_dir,
        SETTINGS.figures_dir,
        SETTINGS.reports_dir,
        SETTINGS.logs_dir,
    )
    logger = get_logger("bloc2", SETTINGS.logs_dir / "bloc2.log")
    logger.info("Démarrage du Bloc 2 : analyse exploratoire et statistique")

    dataset_path = get_dataset_path(logger=logger)
    raw_dataframe = load_pandas_dataset(dataset_path)
    analysis_dataframe = prepare_analysis_view(raw_dataframe)
    logger.info("Dataset chargé : %s lignes", len(raw_dataframe))

    descriptive = run_descriptive(raw_dataframe, analysis_dataframe)
    inferential = run_inferential(analysis_dataframe)
    multivariate = run_multivariate(analysis_dataframe)
    run_visualizations(
        analysis_dataframe, descriptive, multivariate
    )

    spark = create_spark_session()
    try:
        spark_metrics = run_spark_analysis(spark, dataset_path)
    finally:
        spark.stop()

    report_path = build_report(
        descriptive, inferential, multivariate, spark_metrics
    )
    manifest = {
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "dataset_source": str(dataset_path),
        "rows": descriptive["overview"]["rows"],
        "tables_directory": str(SETTINGS.tables_dir),
        "figures_directory": str(SETTINGS.figures_dir),
        "report": str(report_path),
        "spark": spark_metrics,
    }
    save_json(manifest, SETTINGS.output_dir / "manifest.json")
    logger.info("Bloc 2 terminé. Rapport : %s", report_path)


if __name__ == "__main__":
    run_analysis()
