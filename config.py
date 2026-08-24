"""Configuration centralisée de la plateforme Data Science diabète.

Un seul fichier ``.env`` et un seul module ``config.py`` sont partagés par les
six blocs. Les services Docker exécutés à la demande peuvent fournir
``ACTIVE_BLOC``. Dans Jupyter, tous les notebooks utilisent le même kernel et
le bloc est déduit du répertoire courant. Cette logique fonctionne également
depuis un terminal VS Code attaché au conteneur.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import sys

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")

BLOC1_DIR = ROOT_DIR / "Bloc1"
BLOC2_DIR = ROOT_DIR / "Bloc2"
BLOC3_DIR = ROOT_DIR / "Bloc3"
BLOC4_DIR = ROOT_DIR / "Bloc4"
BLOC5_DIR = ROOT_DIR / "Bloc5"
BLOC6_DIR = ROOT_DIR / "Bloc6"


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_bool(name: str, default: bool = False) -> bool:
    return _as_bool(os.getenv(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_list(name: str, default: list[str]) -> list[str]:
    value = os.getenv(name)
    if not value:
        return default
    return [item.strip() for item in value.split("|") if item.strip()]


def _detect_active_bloc() -> int:
    explicit = os.getenv("ACTIVE_BLOC", "").strip()
    if explicit in {"1", "2", "3", "4", "5", "6"}:
        return int(explicit)

    candidates = [Path.cwd().resolve()]
    if sys.argv and sys.argv[0]:
        try:
            candidates.insert(0, Path(sys.argv[0]).resolve())
        except OSError:
            pass

    for candidate in candidates:
        for part in reversed(candidate.parts):
            match = re.fullmatch(r"bloc([1-6])", part, flags=re.IGNORECASE)
            if match:
                return int(match.group(1))
    return 1


ACTIVE_BLOC = _detect_active_bloc()
RANDOM_SEED = _env_int("RANDOM_SEED", 42)

# ---------------------------------------------------------------------------
# Configuration commune Spark / MinIO
# ---------------------------------------------------------------------------
SPARK_MASTER = os.getenv("SPARK_MASTER", "spark://spark-master:7077")
SPARK_VERSION = os.getenv("SPARK_VERSION", "3.5.7")
JAVA_MAJOR_VERSION = os.getenv("JAVA_MAJOR_VERSION", "11")
SPARK_DRIVER_HOST = os.getenv("SPARK_DRIVER_HOST", "jupyter")
SPARK_DRIVER_PORT = _env_int("SPARK_DRIVER_PORT", 0)
SPARK_BLOCK_MANAGER_PORT = _env_int("SPARK_BLOCK_MANAGER_PORT", 0)
SPARK_DRIVER_MEMORY = os.getenv("SPARK_DRIVER_MEMORY", "4g")
SPARK_EXECUTOR_MEMORY = os.getenv("SPARK_EXECUTOR_MEMORY", "4g")
SPARK_SHUFFLE_PARTITIONS = _env_int("SPARK_SHUFFLE_PARTITIONS", 8)

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "minio:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "change-me")
MINIO_SECURE = _env_bool("MINIO_SECURE", False)
MINIO_BUCKET_RAW = os.getenv("MINIO_BUCKET_RAW", "raw")
MINIO_BUCKET_INTERIM = os.getenv("MINIO_BUCKET_INTERIM", "interim")
MINIO_BUCKET_PROCESSED = os.getenv("MINIO_BUCKET_PROCESSED", "processed")
BRFSS_PREFIX = os.getenv("BRFSS_PREFIX", "brfss2023")
DRUG_REVIEWS_PREFIX = os.getenv("DRUG_REVIEWS_PREFIX", "drug_reviews")
MINIO_DATASET_PREFIX = os.getenv(
    "MINIO_DATASET_PREFIX", f"{BRFSS_PREFIX}/screening_dataset"
)
REFRESH_FROM_MINIO = _env_bool("REFRESH_FROM_MINIO", True)

HTTP_TIMEOUT = _env_int("HTTP_TIMEOUT", 120)
HTTP_MAX_RETRIES = _env_int("HTTP_MAX_RETRIES", 3)
HTTP_REQUEST_DELAY = float(os.getenv("HTTP_REQUEST_DELAY", "1.0"))


# ---------------------------------------------------------------------------
# Bloc 1
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Bloc1Settings:
    project_name: str = os.getenv("BLOC1_PROJECT_NAME", "bloc1_infrastructure_donnees")
    pipeline_version: str = os.getenv("PIPELINE_VERSION", "2.0-auto-download")

    source_page_url: str = os.getenv(
        "SOURCE_PAGE_URL",
        "https://www.cdc.gov/brfss/annual_data/annual_2023.html",
    )
    brfss_fallback_url: str = os.getenv(
        "BRFSS_FALLBACK_URL",
        "https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip",
    )
    codebook_fallback_url: str = os.getenv(
        "CODEBOOK_FALLBACK_URL",
        "https://www.cdc.gov/brfss/annual_data/2023/zip/codebook23_llcp-v2-508.zip",
    )
    http_user_agent: str = os.getenv(
        "HTTP_USER_AGENT", "DiabetesDataPipeline/1.0"
    )
    http_timeout: int = _env_int("HTTP_TIMEOUT", 120)
    http_max_retries: int = _env_int("HTTP_MAX_RETRIES", 3)
    http_request_delay: float = float(os.getenv("HTTP_REQUEST_DELAY", "1.0"))
    download_chunk_size: int = _env_int("DOWNLOAD_CHUNK_SIZE", 8388608)
    force_download: bool = _env_bool("FORCE_DOWNLOAD", False)

    work_dir: Path = BLOC1_DIR / "data/work"
    output_dir: Path = BLOC1_DIR / "data/outputs"
    input_dir: Path = BLOC1_DIR / "data/input"
    xpt_chunk_size: int = _env_int("XPT_CHUNK_SIZE", 20000)

    downloads_dir: Path = work_dir / "downloads"
    raw_dir: Path = work_dir / "raw"
    interim_dir: Path = work_dir / "interim"
    processed_dir: Path = work_dir / "processed"

    local_brfss_zip: Path = downloads_dir / "LLCP2023XPT.zip"
    local_codebook_zip: Path = downloads_dir / "codebook23_llcp-v2-508.zip"
    local_source_page: Path = raw_dir / "annual_2023.html"
    local_xpt: Path = raw_dir / "LLCP2023.XPT"
    local_codebook_html: Path = raw_dir / "codebook23_llcp.html"
    local_raw_parquet: Path = raw_dir / "LLCP2023_full.parquet"
    local_codebook_catalog: Path = raw_dir / "codebook_variables.csv"
    local_codebook_modalities: Path = raw_dir / "codebook_modalities.csv"
    local_source_manifest: Path = raw_dir / "source_manifest.json"

    local_interim_parquet: Path = interim_dir / "selected_dataset"
    local_selected_variables: Path = interim_dir / "selected_variables.csv"
    local_processed_parquet: Path = processed_dir / "screening_dataset"
    local_quality_report: Path = output_dir / "quality_report.json"
    local_schema_report: Path = output_dir / "dataset_schema.json"
    local_cleaning_rules: Path = output_dir / "cleaning_rules.csv"

    spark_master: str = SPARK_MASTER
    spark_version: str = SPARK_VERSION
    java_major_version: str = JAVA_MAJOR_VERSION
    spark_driver_host: str = SPARK_DRIVER_HOST
    spark_driver_port: int = SPARK_DRIVER_PORT
    spark_block_manager_port: int = SPARK_BLOCK_MANAGER_PORT
    spark_driver_memory: str = SPARK_DRIVER_MEMORY
    spark_executor_memory: str = SPARK_EXECUTOR_MEMORY
    spark_shuffle_partitions: int = SPARK_SHUFFLE_PARTITIONS

    minio_endpoint: str = MINIO_ENDPOINT
    minio_access_key: str = MINIO_ACCESS_KEY
    minio_secret_key: str = MINIO_SECRET_KEY
    minio_secure: bool = MINIO_SECURE
    minio_bucket_raw: str = MINIO_BUCKET_RAW
    minio_bucket_interim: str = MINIO_BUCKET_INTERIM
    minio_bucket_processed: str = MINIO_BUCKET_PROCESSED

    raw_source_page_object: str = f"{BRFSS_PREFIX}/metadata/annual_2023.html"
    raw_brfss_zip_object: str = f"{BRFSS_PREFIX}/archives/LLCP2023XPT.zip"
    raw_codebook_zip_object: str = f"{BRFSS_PREFIX}/archives/codebook23_llcp-v2-508.zip"
    raw_xpt_object: str = f"{BRFSS_PREFIX}/extracted/LLCP2023.XPT"
    raw_codebook_html_object: str = f"{BRFSS_PREFIX}/extracted/codebook23_llcp.html"
    raw_parquet_object: str = f"{BRFSS_PREFIX}/parquet/LLCP2023_full.parquet"
    raw_codebook_catalog_object: str = f"{BRFSS_PREFIX}/metadata/codebook_variables.csv"
    raw_codebook_modalities_object: str = f"{BRFSS_PREFIX}/metadata/codebook_modalities.csv"
    raw_source_manifest_object: str = f"{BRFSS_PREFIX}/metadata/source_manifest.json"
    interim_parquet_prefix: str = f"{BRFSS_PREFIX}/selected_dataset"
    interim_variables_object: str = f"{BRFSS_PREFIX}/metadata/selected_variables.csv"
    processed_parquet_prefix: str = f"{BRFSS_PREFIX}/screening_dataset"
    processed_quality_object: str = f"{BRFSS_PREFIX}/metadata/quality_report.json"
    processed_schema_object: str = f"{BRFSS_PREFIX}/metadata/dataset_schema.json"
    processed_cleaning_rules_object: str = f"{BRFSS_PREFIX}/metadata/cleaning_rules.csv"

    postgres_host: str = os.getenv("POSTGRES_HOST", "postgres")
    postgres_port: int = _env_int("POSTGRES_PORT", 5432)
    postgres_db: str = os.getenv("POSTGRES_DB", "screening")
    postgres_user: str = os.getenv("POSTGRES_USER", "screening")
    postgres_password: str = os.getenv("POSTGRES_PASSWORD", "change-me")

    @property
    def postgres_jdbc_url(self) -> str:
        return (
            f"jdbc:postgresql://{self.postgres_host}:{self.postgres_port}/"
            f"{self.postgres_db}"
        )

    @property
    def postgres_dsn(self) -> str:
        return (
            f"host={self.postgres_host} port={self.postgres_port} "
            f"dbname={self.postgres_db} user={self.postgres_user} "
            f"password={self.postgres_password}"
        )


# ---------------------------------------------------------------------------
# Bloc 2
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Bloc2Settings:
    project_name: str = os.getenv("BLOC2_PROJECT_NAME", "bloc2_analyse_statistique")
    data_source: str = os.getenv("DATA_SOURCE", "minio")

    data_dir: Path = BLOC2_DIR / "data"
    input_dir: Path = data_dir / "input"
    output_dir: Path = data_dir / "outputs"
    tables_dir: Path = output_dir / "tables"
    figures_dir: Path = output_dir / "figures"
    reports_dir: Path = output_dir / "reports"
    logs_dir: Path = data_dir / "logs"
    local_dataset_dir: Path = input_dir / "screening_dataset"

    minio_endpoint: str = MINIO_ENDPOINT
    minio_access_key: str = MINIO_ACCESS_KEY
    minio_secret_key: str = MINIO_SECRET_KEY
    minio_secure: bool = MINIO_SECURE
    minio_bucket_processed: str = MINIO_BUCKET_PROCESSED
    minio_dataset_prefix: str = MINIO_DATASET_PREFIX
    refresh_from_minio: bool = REFRESH_FROM_MINIO

    spark_master: str = SPARK_MASTER
    spark_version: str = SPARK_VERSION
    java_major_version: str = JAVA_MAJOR_VERSION
    spark_driver_host: str = SPARK_DRIVER_HOST
    spark_driver_port: int = SPARK_DRIVER_PORT
    spark_block_manager_port: int = SPARK_BLOCK_MANAGER_PORT
    spark_driver_memory: str = SPARK_DRIVER_MEMORY
    spark_executor_memory: str = SPARK_EXECUTOR_MEMORY
    spark_shuffle_partitions: int = SPARK_SHUFFLE_PARTITIONS

    alpha: float = float(os.getenv("ALPHA", "0.05"))
    plot_sample_size: int = _env_int("PLOT_SAMPLE_SIZE", 30000)
    random_seed: int = RANDOM_SEED


TARGET = "diabetes_reported"
WEIGHT = "survey_weight"

CONTINUOUS_COLUMNS = ["bmi", "mental_health_days", "physical_health_days"]
ORDINAL_COLUMNS = ["general_health", "age_group", "education", "income"]
BINARY_COLUMNS = [
    "sex",
    "medical_cost_barrier",
    "current_smoker",
    "physical_inactivity",
    "high_blood_pressure",
    "high_cholesterol",
    "heavy_drinking",
]
ANALYSIS_COLUMNS = [
    TARGET,
    *CONTINUOUS_COLUMNS,
    *ORDINAL_COLUMNS,
    *BINARY_COLUMNS,
    WEIGHT,
]
VARIABLE_LABELS = {
    TARGET: "Diagnostic de diabète déclaré",
    "bmi": "Indice de masse corporelle",
    "mental_health_days": "Jours de mauvaise santé mentale",
    "physical_health_days": "Jours de mauvaise santé physique",
    "general_health": "État de santé général",
    "age_group": "Tranche d'âge",
    "education": "Niveau d'éducation",
    "income": "Tranche de revenu",
    "sex": "Sexe",
    "medical_cost_barrier": "Renoncement aux soins pour coût",
    "current_smoker": "Tabagisme actuel",
    "physical_inactivity": "Inactivité physique",
    "high_blood_pressure": "Hypertension déclarée",
    "high_cholesterol": "Cholestérol élevé déclaré",
    "heavy_drinking": "Consommation excessive d'alcool",
    WEIGHT: "Poids d'enquête",
}
CATEGORY_LABELS = {
    TARGET: {0: "Non déclaré", 1: "Déclaré"},
    "sex": {0: "Homme", 1: "Femme", -1: "Inconnu"},
    "general_health": {
        1: "Excellente", 2: "Très bonne", 3: "Bonne",
        4: "Moyenne", 5: "Mauvaise", -1: "Inconnu",
    },
    "age_group": {
        1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39",
        5: "40-44", 6: "45-49", 7: "50-54", 8: "55-59",
        9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79",
        13: "80+", -1: "Inconnu",
    },
    "education": {
        1: "Jamais scolarisé", 2: "École élémentaire", 3: "Collège",
        4: "Lycée", 5: "Études supérieures courtes",
        6: "Diplôme universitaire", -1: "Inconnu",
    },
    "income": {
        1: "< 10k", 2: "10-15k", 3: "15-20k", 4: "20-25k",
        5: "25-35k", 6: "35-50k", 7: "50-75k", 8: "75-100k",
        9: "100-150k", 10: "150-200k", 11: ">= 200k",
        -1: "Inconnu",
    },
}
for _binary in BINARY_COLUMNS:
    if _binary != "sex":
        CATEGORY_LABELS[_binary] = {0: "Non", 1: "Oui", -1: "Inconnu"}


# ---------------------------------------------------------------------------
# Bloc 3
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Bloc3Settings:
    project_name: str = os.getenv("BLOC3_PROJECT_NAME", "bloc3_machine_learning_structure")

    data_dir: Path = BLOC3_DIR / "data"
    input_dir: Path = data_dir / "input"
    output_dir: Path = data_dir / "outputs"
    models_dir: Path = output_dir / "models"
    metrics_dir: Path = output_dir / "metrics"
    figures_dir: Path = output_dir / "figures"
    reports_dir: Path = output_dir / "reports"
    clusters_dir: Path = output_dir / "clusters"
    logs_dir: Path = data_dir / "logs"
    local_dataset_dir: Path = input_dir / "screening_dataset"

    minio_endpoint: str = MINIO_ENDPOINT
    minio_access_key: str = MINIO_ACCESS_KEY
    minio_secret_key: str = MINIO_SECRET_KEY
    minio_secure: bool = MINIO_SECURE
    minio_bucket_processed: str = MINIO_BUCKET_PROCESSED
    minio_dataset_prefix: str = MINIO_DATASET_PREFIX
    refresh_from_minio: bool = REFRESH_FROM_MINIO

    random_seed: int = RANDOM_SEED
    test_size: float = float(os.getenv("TEST_SIZE", "0.20"))
    validation_size: float = float(os.getenv("VALIDATION_SIZE", "0.25"))
    target_recall: float = float(os.getenv("TARGET_RECALL", "0.80"))
    tuning_sample_size: int = _env_int("TUNING_SAMPLE_SIZE", 80000)
    max_model_rows: int = _env_int("MAX_MODEL_ROWS", 0)
    cluster_sample_size: int = _env_int("CLUSTER_SAMPLE_SIZE", 30000)
    silhouette_sample_size: int = _env_int("SILHOUETTE_SAMPLE_SIZE", 10000)
    kmeans_min_k: int = _env_int("KMEANS_MIN_K", 2)
    kmeans_max_k: int = _env_int("KMEANS_MAX_K", 8)


CONTINUOUS_FEATURES = list(CONTINUOUS_COLUMNS)
ORDINAL_FEATURES = list(ORDINAL_COLUMNS)
BINARY_FEATURES = list(BINARY_COLUMNS)
FEATURES = [*CONTINUOUS_FEATURES, *ORDINAL_FEATURES, *BINARY_FEATURES]
REQUIRED_COLUMNS = [TARGET, *FEATURES, WEIGHT]
FEATURE_LABELS = {key: value for key, value in VARIABLE_LABELS.items() if key in FEATURES}


# ---------------------------------------------------------------------------
# Bloc 4
# ---------------------------------------------------------------------------
BLOC4_DATA_DIR = BLOC4_DIR / "data"
BLOC4_INPUT_DIR = BLOC4_DATA_DIR / "input"
BLOC4_WORK_DIR = BLOC4_DATA_DIR / "work"
BLOC4_DOWNLOADS_DIR = BLOC4_WORK_DIR / "downloads"
BLOC4_EXTRACTED_DIR = BLOC4_WORK_DIR / "extracted"
BLOC4_INTERIM_DIR = BLOC4_WORK_DIR / "interim"
BLOC4_PROCESSED_DIR = BLOC4_DATA_DIR / "processed"
BLOC4_OUTPUT_DIR = BLOC4_DATA_DIR / "outputs"
BLOC4_MODEL_DIR = BLOC4_OUTPUT_DIR / "models"
BLOC4_METRICS_DIR = BLOC4_OUTPUT_DIR / "metrics"
BLOC4_FIGURES_DIR = BLOC4_OUTPUT_DIR / "figures"
BLOC4_GENERATED_DIR = BLOC4_OUTPUT_DIR / "generated"
BLOC4_AUGMENTATION_DIR = BLOC4_OUTPUT_DIR / "augmentation"
BLOC4_LOG_DIR = BLOC4_DATA_DIR / "logs"

BLOC4_MINIO_BUCKET_RAW = MINIO_BUCKET_RAW
BLOC4_MINIO_BUCKET_INTERIM = MINIO_BUCKET_INTERIM
BLOC4_MINIO_BUCKET_PROCESSED = MINIO_BUCKET_PROCESSED
BLOC4_RAW_ARCHIVE_OBJECT = f"{DRUG_REVIEWS_PREFIX}/archives/drug_reviews.zip"
BLOC4_RAW_TRAIN_OBJECT = f"{DRUG_REVIEWS_PREFIX}/extracted/drugsComTrain_raw.csv"
BLOC4_RAW_TEST_OBJECT = f"{DRUG_REVIEWS_PREFIX}/extracted/drugsComTest_raw.csv"
BLOC4_RAW_MANIFEST_OBJECT = f"{DRUG_REVIEWS_PREFIX}/metadata/source_manifest.json"
BLOC4_INTERIM_OBJECT = f"{DRUG_REVIEWS_PREFIX}/diabetes_reviews/selected_reviews.parquet"
BLOC4_INTERIM_METADATA_OBJECT = f"{DRUG_REVIEWS_PREFIX}/metadata/selected_columns.json"
BLOC4_PROCESSED_PREFIX = f"{DRUG_REVIEWS_PREFIX}/sentiment_dataset"
BLOC4_PROCESSED_METADATA_PREFIX = f"{DRUG_REVIEWS_PREFIX}/metadata"
KAGGLE_ARCHIVE_URL = os.getenv(
    "KAGGLE_ARCHIVE_URL",
    "https://www.kaggle.com/api/v1/datasets/download/jessicali9530/kuc-hackathon-winter-2018",
)

KAGGLE_AUTO_DOWNLOAD = _env_bool("KAGGLE_AUTO_DOWNLOAD", True)
KAGGLE_DATASET = os.getenv("KAGGLE_DATASET", "jessicali9530/kuc-hackathon-winter-2018")
DIABETES_CONDITIONS = _env_list(
    "DIABETES_CONDITIONS",
    ["Diabetes, Type 1", "Diabetes, Type 2", "Gestational Diabetes"],
)
NEGATIVE_MAX_RATING = _env_int("NEGATIVE_MAX_RATING", 4)
POSITIVE_MIN_RATING = _env_int("POSITIVE_MIN_RATING", 7)
TFIDF_MAX_FEATURES = _env_int("TFIDF_MAX_FEATURES", 2000)
DENSE_EPOCHS = _env_int("DENSE_EPOCHS", 20)
BATCH_SIZE = _env_int("BATCH_SIZE", 128)
PRETRAINED_MODEL = os.getenv("PRETRAINED_MODEL", "distilbert-base-uncased")
PRETRAINED_TRAIN_MAX = _env_int("PRETRAINED_TRAIN_MAX", 2000)
PRETRAINED_TEST_MAX = _env_int("PRETRAINED_TEST_MAX", 500)
PRETRAINED_EPOCHS = _env_int("PRETRAINED_EPOCHS", 1)
PRETRAINED_BATCH_SIZE = _env_int("PRETRAINED_BATCH_SIZE", 16)
# GAN séquentiel inspiré de SeqGAN, au niveau des mots.
# Le générateur est pré-entraîné en modèle de langage puis optimisé par
# policy gradient avec une récompense fournie par le discriminateur.
SEQGAN_MAX_REVIEWS = _env_int("SEQGAN_MAX_REVIEWS", 900)
SEQGAN_MIN_SENTENCE_TOKENS = _env_int("SEQGAN_MIN_SENTENCE_TOKENS", 5)
SEQGAN_MAX_SEQUENCE_LENGTH = _env_int("SEQGAN_MAX_SEQUENCE_LENGTH", 12)
SEQGAN_VOCAB_SIZE = _env_int("SEQGAN_VOCAB_SIZE", 1000)
SEQGAN_EMBEDDING_DIM = _env_int("SEQGAN_EMBEDDING_DIM", 64)
SEQGAN_HIDDEN_DIM = _env_int("SEQGAN_HIDDEN_DIM", 128)
SEQGAN_BATCH_SIZE = _env_int("SEQGAN_BATCH_SIZE", 64)
SEQGAN_PRETRAIN_EPOCHS = _env_int("SEQGAN_PRETRAIN_EPOCHS", 30)
SEQGAN_DISCRIMINATOR_PRETRAIN_EPOCHS = _env_int(
    "SEQGAN_DISCRIMINATOR_PRETRAIN_EPOCHS", 3
)
SEQGAN_ADVERSARIAL_EPOCHS = _env_int("SEQGAN_ADVERSARIAL_EPOCHS", 6)
SEQGAN_GENERATOR_LR = float(os.getenv("SEQGAN_GENERATOR_LR", "0.001"))
SEQGAN_DISCRIMINATOR_LR = float(os.getenv("SEQGAN_DISCRIMINATOR_LR", "0.0002"))
SEQGAN_SAMPLES = _env_int("SEQGAN_SAMPLES", 20)
SEQGAN_TEMPERATURE = float(os.getenv("SEQGAN_TEMPERATURE", "0.75"))
SEQGAN_SAMPLE_EVERY = _env_int("SEQGAN_SAMPLE_EVERY", 3)

# Augmentation BERT : expérience NLP indépendante du modèle servi.
# Elle produit des artefacts séparés et ne remplace aucun modèle automatiquement.
BERT_AUG_MODEL = os.getenv("BERT_AUG_MODEL", "distilbert-base-uncased")
BERT_AUG_MAX_REVIEWS = _env_int("BERT_AUG_MAX_REVIEWS", 300)
BERT_AUG_TOP_K = _env_int("BERT_AUG_TOP_K", 5)
BERT_AUG_MAX_LENGTH = _env_int("BERT_AUG_MAX_LENGTH", 192)
BERT_AUG_RETRAIN = _env_bool("BERT_AUG_RETRAIN", True)


# ---------------------------------------------------------------------------
# Bloc 5
# ---------------------------------------------------------------------------
BLOC5_DATA_DIR = BLOC5_DIR / "data"
BLOC5_INPUT_DIR = BLOC5_DATA_DIR / "input"
BLOC5_OUTPUT_DIR = BLOC5_DATA_DIR / "outputs"
BLOC5_LOG_DIR = BLOC5_DATA_DIR / "logs"

# Les artefacts sont lus directement à leur emplacement de production.
SCREENING_MODEL_PATH = BLOC3_DIR / "data/outputs/models/screening_pipeline.joblib"
SCREENING_METADATA_PATH = BLOC3_DIR / "data/outputs/models/screening_metadata.json"
SENTIMENT_MODEL_PATH = BLOC4_MODEL_DIR / "tfidf_dense.keras"
SENTIMENT_VECTORIZER_PATH = BLOC4_MODEL_DIR / "tfidf_vectorizer.joblib"
SENTIMENT_METADATA_PATH = BLOC4_METRICS_DIR / "sentiment_metadata.json"
DRUG_REVIEWS_SOURCE_PATH = BLOC4_PROCESSED_DIR / "diabetes_reviews.parquet"
DRUG_REVIEWS_STORE_PATH = BLOC5_OUTPUT_DIR / "reviews_drugs.csv"

PROJECT_NAME = os.getenv("BLOC5_PROJECT_NAME", "bloc5_industrialisation_ml_dl")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MLFLOW_EXPERIMENT = os.getenv(
    "MLFLOW_EXPERIMENT", "diabetes-industrialisation"
)
SCREENING_MODEL_NAME = os.getenv("SCREENING_MODEL_NAME", "diabetes-screening-model")
SENTIMENT_MODEL_NAME = os.getenv("SENTIMENT_MODEL_NAME", "drug-sentiment-model")
API_URL = os.getenv("API_URL", "http://api:8000")
SCREENING_FEATURES = list(FEATURES)


# ---------------------------------------------------------------------------
# Alias de compatibilité pour le code existant de chaque bloc
# ---------------------------------------------------------------------------
BLOC1_SETTINGS = Bloc1Settings()
BLOC2_SETTINGS = Bloc2Settings()
BLOC3_SETTINGS = Bloc3Settings()

if ACTIVE_BLOC == 1:
    SETTINGS = BLOC1_SETTINGS
elif ACTIVE_BLOC == 2:
    SETTINGS = BLOC2_SETTINGS
elif ACTIVE_BLOC == 3:
    SETTINGS = BLOC3_SETTINGS
else:
    # Les Blocs 4, 5 et 6 n'utilisent pas SETTINGS, mais cet alias permet une
    # inspection interactive sans erreur si le module est exploré dans Jupyter.
    SETTINGS = BLOC3_SETTINGS

if ACTIVE_BLOC == 4:
    INPUT_DIR = BLOC4_INPUT_DIR
    PROCESSED_DIR = BLOC4_PROCESSED_DIR
    OUTPUT_DIR = BLOC4_OUTPUT_DIR
    MODEL_DIR = BLOC4_MODEL_DIR
    METRICS_DIR = BLOC4_METRICS_DIR
    FIGURES_DIR = BLOC4_FIGURES_DIR
    GENERATED_DIR = BLOC4_GENERATED_DIR
    LOG_DIR = BLOC4_LOG_DIR
elif ACTIVE_BLOC == 5:
    INPUT_DIR = BLOC5_INPUT_DIR
    OUTPUT_DIR = BLOC5_OUTPUT_DIR
    LOG_DIR = BLOC5_LOG_DIR

# Création des répertoires légers nécessaires aux Blocs 4 et 5.
for _directory in (
    BLOC4_INPUT_DIR,
    BLOC4_WORK_DIR,
    BLOC4_DOWNLOADS_DIR,
    BLOC4_EXTRACTED_DIR,
    BLOC4_INTERIM_DIR,
    BLOC4_PROCESSED_DIR,
    BLOC4_MODEL_DIR,
    BLOC4_METRICS_DIR,
    BLOC4_FIGURES_DIR,
    BLOC4_GENERATED_DIR,
    BLOC4_AUGMENTATION_DIR,
    BLOC4_LOG_DIR,
    BLOC5_INPUT_DIR,
    BLOC5_OUTPUT_DIR,
    BLOC5_LOG_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)
