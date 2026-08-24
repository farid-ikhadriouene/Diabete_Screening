"""Point d'entrée du Bloc 3."""

from datetime import datetime, timezone

from config import SETTINGS
from src.data_access import load_dataset
from src.report import generate_report
from src.supervised import run_supervised
from src.unsupervised import run_unsupervised
from utils.io_utils import write_json
from utils.logger import get_logger

LOGGER = get_logger("bloc3", SETTINGS.logs_dir / "bloc3.log")


def prepare_directories() -> None:
    for path in (
        SETTINGS.input_dir,
        SETTINGS.models_dir,
        SETTINGS.metrics_dir,
        SETTINGS.figures_dir,
        SETTINGS.reports_dir,
        SETTINGS.clusters_dir,
        SETTINGS.logs_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    prepare_directories()
    started_at = datetime.now(timezone.utc)
    LOGGER.info("Démarrage du Bloc 3 : Machine Learning supervisé et non supervisé")

    dataframe = load_dataset()
    LOGGER.info("Dataset chargé : %s lignes, %s colonnes", *dataframe.shape)

    LOGGER.info("Classification supervisée")
    supervised = run_supervised(dataframe)

    LOGGER.info("Segmentation K-Means et PCA")
    unsupervised = run_unsupervised(dataframe)

    generate_report(len(dataframe), supervised, unsupervised)
    manifest = {
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": len(dataframe),
        "supervised": supervised,
        "unsupervised": unsupervised,
        "status": "success",
    }
    write_json(SETTINGS.reports_dir / "run_manifest.json", manifest)
    LOGGER.info("Bloc 3 terminé. Résultats dans data/outputs")


if __name__ == "__main__":
    main()
