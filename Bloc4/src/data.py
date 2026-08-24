"""Pipeline de données du Bloc 4 : RAW -> INTERIM -> PROCESSED dans MinIO."""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
import zipfile

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from config import (
    BLOC4_DOWNLOADS_DIR,
    BLOC4_EXTRACTED_DIR,
    BLOC4_INPUT_DIR,
    BLOC4_INTERIM_DIR,
    BLOC4_INTERIM_OBJECT,
    BLOC4_INTERIM_METADATA_OBJECT,
    BLOC4_MINIO_BUCKET_INTERIM,
    BLOC4_MINIO_BUCKET_PROCESSED,
    BLOC4_MINIO_BUCKET_RAW,
    BLOC4_PROCESSED_DIR,
    BLOC4_PROCESSED_METADATA_PREFIX,
    BLOC4_PROCESSED_PREFIX,
    BLOC4_RAW_ARCHIVE_OBJECT,
    BLOC4_RAW_MANIFEST_OBJECT,
    BLOC4_RAW_TEST_OBJECT,
    BLOC4_RAW_TRAIN_OBJECT,
    DIABETES_CONDITIONS,
    HTTP_MAX_RETRIES,
    HTTP_REQUEST_DELAY,
    HTTP_TIMEOUT,
    KAGGLE_ARCHIVE_URL,
    KAGGLE_AUTO_DOWNLOAD,
    KAGGLE_DATASET,
    NEGATIVE_MAX_RATING,
    POSITIVE_MIN_RATING,
    RANDOM_SEED,
)
from src.preprocess import clean_text
from utils.logger import get_logger
from utils.minio_client import MinIOStorage

LOGGER = get_logger(__name__)

SOURCE_COLUMNS = [
    "drugName",
    "condition",
    "review",
    "rating",
    "date",
    "usefulCount",
]
INTERIM_COLUMNS = [*SOURCE_COLUMNS, "source_split"]
PROCESSED_COLUMNS = [
    "drugName",
    "condition",
    "review",
    "review_clean",
    "rating",
    "date",
    "usefulCount",
    "sentiment",
    "dataset_split",
]

LOCAL_ARCHIVE = BLOC4_DOWNLOADS_DIR / "drug_reviews.zip"
LOCAL_TRAIN_RAW = BLOC4_EXTRACTED_DIR / "drugsComTrain_raw.csv"
LOCAL_TEST_RAW = BLOC4_EXTRACTED_DIR / "drugsComTest_raw.csv"
LOCAL_INTERIM = BLOC4_INTERIM_DIR / "selected_reviews.parquet"
LOCAL_MANIFEST = BLOC4_DOWNLOADS_DIR / "source_manifest.json"

PROCESSED_FILES = {
    "train": BLOC4_PROCESSED_DIR / "train.parquet",
    "validation": BLOC4_PROCESSED_DIR / "validation.parquet",
    "test": BLOC4_PROCESSED_DIR / "test.parquet",
    "full": BLOC4_PROCESSED_DIR / "diabetes_reviews.parquet",
}

PROCESSED_OBJECTS = {
    name: f"{BLOC4_PROCESSED_PREFIX}/{path.name}"
    for name, path in PROCESSED_FILES.items()
}
PROCESSED_METADATA_OBJECTS = [
    f"{BLOC4_PROCESSED_METADATA_PREFIX}/quality_report.json",
    f"{BLOC4_PROCESSED_METADATA_PREFIX}/schema.json",
    f"{BLOC4_PROCESSED_METADATA_PREFIX}/cleaning_rules.json",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prepare_local_directories() -> None:
    for directory in (
        BLOC4_DOWNLOADS_DIR,
        BLOC4_EXTRACTED_DIR,
        BLOC4_INTERIM_DIR,
        BLOC4_PROCESSED_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def _candidate_files(root: Path) -> tuple[list[Path], list[Path]]:
    files = [path for path in root.rglob("*") if path.is_file()]
    train = [path for path in files if "drugscomtrain_raw" in path.name.lower()]
    test = [path for path in files if "drugscomtest_raw" in path.name.lower()]
    return train, test


def _download_archive_http(url: str, destination: Path) -> dict:
    """Télécharge l'archive publique avec requests et contrôle le ZIP obtenu."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None

    for attempt in range(1, HTTP_MAX_RETRIES + 1):
        try:
            LOGGER.info("Téléchargement de l'archive Kaggle, tentative %s", attempt)
            with requests.get(url, stream=True, timeout=HTTP_TIMEOUT) as response:
                response.raise_for_status()
                with destination.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            file.write(chunk)

            if not zipfile.is_zipfile(destination):
                raise ValueError("Le fichier téléchargé n'est pas une archive ZIP valide.")

            return {
                "url": url,
                "source": "kaggle_public_download",
                "archive_kind": "source_archive",
                "size_bytes": destination.stat().st_size,
            }
        except Exception as error:
            last_error = error
            destination.unlink(missing_ok=True)
            if attempt < HTTP_MAX_RETRIES:
                time.sleep(HTTP_REQUEST_DELAY)

    raise RuntimeError("Téléchargement direct Kaggle impossible.") from last_error


def _build_archive_from_kagglehub(destination: Path) -> dict:
    """Solution de repli : télécharge les fichiers puis les regroupe dans un ZIP."""
    import kagglehub

    LOGGER.warning("Utilisation du téléchargement de repli KaggleHub.")
    downloaded_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    train_files, test_files = _candidate_files(downloaded_dir)
    if not train_files or not test_files:
        raise FileNotFoundError(
            "Les fichiers drugsComTrain_raw et drugsComTest_raw sont introuvables "
            "dans le téléchargement KaggleHub."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(train_files[0], arcname=train_files[0].name)
        archive.write(test_files[0], arcname=test_files[0].name)

    return {
        "url": f"kagglehub://{KAGGLE_DATASET}",
        "source": "kagglehub_fallback",
        "archive_kind": "reconstructed_from_downloaded_source_files",
        "size_bytes": destination.stat().st_size,
    }


def _local_archive_fallback() -> Path | None:
    exact = BLOC4_INPUT_DIR / "drug_reviews.zip"
    if exact.exists():
        return exact
    candidates = sorted(BLOC4_INPUT_DIR.glob("*.zip"))
    return candidates[0] if candidates else None


def ensure_raw_archive(storage: MinIOStorage, force: bool = False) -> dict:
    """Garantit que l'archive source est présente dans RAW."""
    if storage.object_exists(BLOC4_MINIO_BUCKET_RAW, BLOC4_RAW_ARCHIVE_OBJECT) and not force:
        storage.download_file(
            BLOC4_MINIO_BUCKET_RAW,
            BLOC4_RAW_ARCHIVE_OBJECT,
            LOCAL_ARCHIVE,
        )
        stat = storage.client.stat_object(
            BLOC4_MINIO_BUCKET_RAW,
            BLOC4_RAW_ARCHIVE_OBJECT,
        )
        return {
            "url": KAGGLE_ARCHIVE_URL,
            "source": "raw_bucket",
            "archive_kind": "source_archive_already_present",
            "size_bytes": stat.size,
            "sha256": _sha256(LOCAL_ARCHIVE),
        }

    if not KAGGLE_AUTO_DOWNLOAD:
        fallback = _local_archive_fallback()
        if fallback is None:
            raise FileNotFoundError(
                "Archive absente de RAW. Activez KAGGLE_AUTO_DOWNLOAD ou déposez "
                "un ZIP source dans Bloc4/data/input/."
            )
        shutil.copy2(fallback, LOCAL_ARCHIVE)
        metadata = {
            "url": "local_fallback",
            "source": "Bloc4/data/input",
            "archive_kind": "local_source_archive",
            "size_bytes": LOCAL_ARCHIVE.stat().st_size,
        }
    else:
        try:
            metadata = _download_archive_http(KAGGLE_ARCHIVE_URL, LOCAL_ARCHIVE)
        except Exception as direct_error:
            LOGGER.warning("Téléchargement direct impossible : %s", direct_error)
            fallback = _local_archive_fallback()
            if fallback is not None:
                shutil.copy2(fallback, LOCAL_ARCHIVE)
                metadata = {
                    "url": "local_fallback",
                    "source": "Bloc4/data/input",
                    "archive_kind": "local_source_archive",
                    "size_bytes": LOCAL_ARCHIVE.stat().st_size,
                }
            else:
                metadata = _build_archive_from_kagglehub(LOCAL_ARCHIVE)

    metadata["sha256"] = _sha256(LOCAL_ARCHIVE)
    storage.upload_file(
        LOCAL_ARCHIVE,
        BLOC4_MINIO_BUCKET_RAW,
        BLOC4_RAW_ARCHIVE_OBJECT,
    )
    return metadata


def _extract_selected_files(archive_path: Path) -> tuple[Path, Path]:
    """Décompresse uniquement les deux fichiers utiles de l'archive."""
    with zipfile.ZipFile(archive_path) as archive:
        members = [member for member in archive.infolist() if not member.is_dir()]
        train_member = next(
            (m for m in members if "drugscomtrain_raw" in Path(m.filename).name.lower()),
            None,
        )
        test_member = next(
            (m for m in members if "drugscomtest_raw" in Path(m.filename).name.lower()),
            None,
        )
        if train_member is None or test_member is None:
            raise FileNotFoundError(
                "L'archive ne contient pas drugsComTrain_raw et drugsComTest_raw."
            )

        for member, destination in (
            (train_member, LOCAL_TRAIN_RAW),
            (test_member, LOCAL_TEST_RAW),
        ):
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)

    return LOCAL_TRAIN_RAW, LOCAL_TEST_RAW


def ensure_raw_extracted(storage: MinIOStorage, force: bool = False) -> tuple[Path, Path]:
    """Conserve aussi les fichiers décompressés dans RAW."""
    raw_objects_exist = all(
        storage.object_exists(BLOC4_MINIO_BUCKET_RAW, object_name)
        for object_name in (BLOC4_RAW_TRAIN_OBJECT, BLOC4_RAW_TEST_OBJECT)
    )
    if raw_objects_exist and not force:
        storage.download_file(
            BLOC4_MINIO_BUCKET_RAW,
            BLOC4_RAW_TRAIN_OBJECT,
            LOCAL_TRAIN_RAW,
        )
        storage.download_file(
            BLOC4_MINIO_BUCKET_RAW,
            BLOC4_RAW_TEST_OBJECT,
            LOCAL_TEST_RAW,
        )
        return LOCAL_TRAIN_RAW, LOCAL_TEST_RAW

    train_path, test_path = _extract_selected_files(LOCAL_ARCHIVE)
    storage.upload_file(
        train_path,
        BLOC4_MINIO_BUCKET_RAW,
        BLOC4_RAW_TRAIN_OBJECT,
    )
    storage.upload_file(
        test_path,
        BLOC4_MINIO_BUCKET_RAW,
        BLOC4_RAW_TEST_OBJECT,
    )
    return train_path, test_path


def read_drug_file(path: Path) -> pd.DataFrame:
    """Lit un fichier Drugs.com CSV/TSV et contrôle les colonnes nécessaires."""
    # La version Kaggle actuelle fournit des CSV, alors que la publication UCI
    # historique est souvent diffusée au format TSV. On accepte les deux formats.
    separator = "\t" if path.suffix.lower() == ".tsv" else ","

    try:
        dataframe = pd.read_csv(path, sep=separator, encoding="utf-8-sig")
    except UnicodeDecodeError:
        dataframe = pd.read_csv(path, sep=separator, encoding="latin-1")
    except pd.errors.ParserError:
        # Repli limité : détection automatique du séparateur, sans ignorer de lignes.
        dataframe = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")

    dataframe = dataframe.loc[:, ~dataframe.columns.astype(str).str.startswith("Unnamed")]
    missing = sorted(set(SOURCE_COLUMNS) - set(dataframe.columns))
    if missing:
        raise ValueError(f"Colonnes attendues absentes de {path.name} : {missing}")
    return dataframe


def build_interim(storage: MinIOStorage, force: bool = False) -> Path:
    """Sélectionne les colonnes utiles et les conditions diabète, sans nettoyage NLP."""
    interim_ready = all(
        storage.object_exists(BLOC4_MINIO_BUCKET_INTERIM, object_name)
        for object_name in (BLOC4_INTERIM_OBJECT, BLOC4_INTERIM_METADATA_OBJECT)
    )
    if interim_ready and not force:
        return storage.download_file(
            BLOC4_MINIO_BUCKET_INTERIM,
            BLOC4_INTERIM_OBJECT,
            LOCAL_INTERIM,
        )

    raw_train = read_drug_file(LOCAL_TRAIN_RAW)[SOURCE_COLUMNS].copy()
    raw_test = read_drug_file(LOCAL_TEST_RAW)[SOURCE_COLUMNS].copy()
    raw_train["source_split"] = "train"
    raw_test["source_split"] = "test"

    dataframe = pd.concat([raw_train, raw_test], ignore_index=True)
    allowed = {condition.casefold() for condition in DIABETES_CONDITIONS}
    condition_as_text = dataframe["condition"].astype("string")
    dataframe = dataframe[condition_as_text.str.casefold().isin(allowed)].copy()
    dataframe = dataframe[INTERIM_COLUMNS]

    LOCAL_INTERIM.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_parquet(LOCAL_INTERIM, index=False)
    storage.upload_file(
        LOCAL_INTERIM,
        BLOC4_MINIO_BUCKET_INTERIM,
        BLOC4_INTERIM_OBJECT,
    )

    interim_metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "columns": INTERIM_COLUMNS,
        "conditions": DIABETES_CONDITIONS,
        "rows": int(len(dataframe)),
        "description": (
            "Sélection des colonnes utiles et des conditions diabète, "
            "sans nettoyage NLP."
        ),
    }
    interim_metadata_path = BLOC4_INTERIM_DIR / "selected_columns.json"
    interim_metadata_path.write_text(
        json.dumps(interim_metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    storage.upload_file(
        interim_metadata_path,
        BLOC4_MINIO_BUCKET_INTERIM,
        BLOC4_INTERIM_METADATA_OBJECT,
    )
    LOGGER.info("INTERIM créé : %s lignes", len(dataframe))
    return LOCAL_INTERIM


def create_sentiment(rating: float) -> int | None:
    if rating <= NEGATIVE_MAX_RATING:
        return 0
    if rating >= POSITIVE_MIN_RATING:
        return 1
    return None


def _clean_interim(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Applique les règles de nettoyage avant le split final."""
    data = dataframe.copy()
    data = data.dropna(subset=["drugName", "condition", "review", "rating"])

    data["drugName"] = data["drugName"].astype(str).str.strip()
    data["condition"] = data["condition"].astype(str).str.strip()
    data["review"] = data["review"].astype(str).str.strip()
    data["rating"] = pd.to_numeric(data["rating"], errors="coerce")
    data["usefulCount"] = (
        pd.to_numeric(data["usefulCount"], errors="coerce")
        .fillna(0)
        .clip(lower=0)
        .astype(int)
    )
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["rating", "date"])

    data["sentiment"] = data["rating"].map(create_sentiment)
    data = data.dropna(subset=["sentiment"]).copy()
    data["sentiment"] = data["sentiment"].astype(int)
    data["review_clean"] = data["review"].map(clean_text)
    data = data[data["review_clean"].str.len() >= 10].copy()

    official_train = data[data["source_split"] == "train"].copy()
    official_test = data[data["source_split"] == "test"].copy()

    official_train = official_train.drop_duplicates(subset=["review_clean"])
    official_test = official_test.drop_duplicates(subset=["review_clean"])

    # Retirer du train les textes déjà présents dans le test officiel.
    test_texts = set(official_test["review_clean"])
    official_train = official_train[~official_train["review_clean"].isin(test_texts)].copy()

    return official_train.reset_index(drop=True), official_test.reset_index(drop=True)


def _write_processed_file(
    dataframe: pd.DataFrame,
    split_name: str,
    local_path: Path,
    storage: MinIOStorage,
) -> None:
    output = dataframe.copy()
    output["dataset_split"] = split_name
    output = output[PROCESSED_COLUMNS]
    local_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(local_path, index=False)
    storage.upload_file(
        local_path,
        BLOC4_MINIO_BUCKET_PROCESSED,
        PROCESSED_OBJECTS[split_name],
    )


def build_processed(storage: MinIOStorage, force: bool = False) -> dict[str, Path]:
    """Nettoie les reviews puis publie les jeux train/validation/test dans PROCESSED."""
    processed_ready = all(
        storage.object_exists(BLOC4_MINIO_BUCKET_PROCESSED, object_name)
        for object_name in [*PROCESSED_OBJECTS.values(), *PROCESSED_METADATA_OBJECTS]
    )
    if not force and processed_ready:
        for name, object_name in PROCESSED_OBJECTS.items():
            storage.download_file(
                BLOC4_MINIO_BUCKET_PROCESSED,
                object_name,
                PROCESSED_FILES[name],
            )
        return dict(PROCESSED_FILES)

    interim = pd.read_parquet(LOCAL_INTERIM)
    official_train, test_df = _clean_interim(interim)

    train_df, validation_df = train_test_split(
        official_train,
        test_size=0.15,
        random_state=RANDOM_SEED,
        stratify=official_train["sentiment"],
    )

    train_df = train_df.reset_index(drop=True)
    validation_df = validation_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    _write_processed_file(train_df, "train", PROCESSED_FILES["train"], storage)
    _write_processed_file(
        validation_df,
        "validation",
        PROCESSED_FILES["validation"],
        storage,
    )
    _write_processed_file(test_df, "test", PROCESSED_FILES["test"], storage)

    full_df = pd.concat(
        [
            train_df.assign(dataset_split="train"),
            validation_df.assign(dataset_split="validation"),
            test_df.assign(dataset_split="test"),
        ],
        ignore_index=True,
    )[PROCESSED_COLUMNS]
    full_df.to_parquet(PROCESSED_FILES["full"], index=False)
    storage.upload_file(
        PROCESSED_FILES["full"],
        BLOC4_MINIO_BUCKET_PROCESSED,
        PROCESSED_OBJECTS["full"],
    )

    quality_report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "conditions": DIABETES_CONDITIONS,
        "interim_rows": int(len(interim)),
        "processed_rows": int(len(full_df)),
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(validation_df)),
        "test_rows": int(len(test_df)),
        "positive_rows": int((full_df["sentiment"] == 1).sum()),
        "negative_rows": int((full_df["sentiment"] == 0).sum()),
        "duplicate_clean_reviews": int(full_df["review_clean"].duplicated().sum()),
        "null_values": {
            key: int(value)
            for key, value in full_df.isna().sum().to_dict().items()
        },
    }
    quality_path = BLOC4_PROCESSED_DIR / "quality_report.json"
    quality_path.write_text(
        json.dumps(quality_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    storage.upload_file(
        quality_path,
        BLOC4_MINIO_BUCKET_PROCESSED,
        f"{BLOC4_PROCESSED_METADATA_PREFIX}/quality_report.json",
    )

    schema_report = {
        "columns": [
            {"name": column, "dtype": str(full_df[column].dtype)}
            for column in full_df.columns
        ]
    }
    schema_path = BLOC4_PROCESSED_DIR / "schema.json"
    schema_path.write_text(
        json.dumps(schema_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    storage.upload_file(
        schema_path,
        BLOC4_MINIO_BUCKET_PROCESSED,
        f"{BLOC4_PROCESSED_METADATA_PREFIX}/schema.json",
    )

    cleaning_rules = {
        "rules": [
            "suppression des valeurs manquantes indispensables",
            "conversion de rating et usefulCount en types numériques",
            "conversion de date en date valide",
            f"rating <= {NEGATIVE_MAX_RATING} : sentiment négatif",
            f"rating >= {POSITIVE_MIN_RATING} : sentiment positif",
            "ratings intermédiaires exclus car ambigus",
            "nettoyage du texte avant tokenisation",
            "reviews nettoyées de moins de 10 caractères exclues",
            "déduplication sur review_clean",
            "retrait du train des reviews présentes dans le test officiel",
            "séparation du train officiel en train et validation stratifiés",
        ]
    }
    rules_path = BLOC4_PROCESSED_DIR / "cleaning_rules.json"
    rules_path.write_text(
        json.dumps(cleaning_rules, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    storage.upload_file(
        rules_path,
        BLOC4_MINIO_BUCKET_PROCESSED,
        f"{BLOC4_PROCESSED_METADATA_PREFIX}/cleaning_rules.json",
    )

    LOGGER.info(
        "PROCESSED créé : train=%s, validation=%s, test=%s",
        len(train_df),
        len(validation_df),
        len(test_df),
    )
    return dict(PROCESSED_FILES)


def prepare_datasets(force: bool = False) -> dict[str, Path]:
    """Exécute le flux complet RAW -> INTERIM -> PROCESSED."""
    _prepare_local_directories()
    storage = MinIOStorage(LOGGER)
    storage.ensure_project_buckets()

    source_metadata = ensure_raw_archive(storage, force=force)
    ensure_raw_extracted(storage, force=force)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": KAGGLE_DATASET,
        "archive": source_metadata,
        "raw_objects": [
            BLOC4_RAW_ARCHIVE_OBJECT,
            BLOC4_RAW_TRAIN_OBJECT,
            BLOC4_RAW_TEST_OBJECT,
        ],
    }
    LOCAL_MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    storage.upload_file(
        LOCAL_MANIFEST,
        BLOC4_MINIO_BUCKET_RAW,
        BLOC4_RAW_MANIFEST_OBJECT,
    )

    build_interim(storage, force=force)
    return build_processed(storage, force=force)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare_datasets(force=args.force)


if __name__ == "__main__":
    main()
