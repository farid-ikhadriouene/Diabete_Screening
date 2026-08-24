"""Étape Extract : collecte web, alimentation de RAW et catalogue du codebook."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import shutil

from bs4 import BeautifulSoup
import pyarrow.parquet as pq

from config import SETTINGS
from utils.archive import extract_single_file
from utils.codebook import (
    build_variable_catalog,
    build_variable_selection,
    parse_codebook_html,
)
from utils.http_client import HttpClient, absolute_url
from utils.io_utils import write_json
from utils.minio_client import MinIOStorage
from utils.xpt import xpt_to_parquet


@dataclass(frozen=True)
class RawZoneResult:
    raw_parquet_path: Path
    variable_selection_path: Path
    codebook_variable_count: int
    source_row_count: int
    source_column_count: int
    source_urls: dict[str, str]


def discover_source_urls(html: str) -> dict[str, str]:
    """Repère les liens vers le XPT et le codebook dans la page annuelle."""
    soup = BeautifulSoup(html, "lxml")
    discovered = {
        "brfss": SETTINGS.brfss_fallback_url,
        "codebook": SETTINGS.codebook_fallback_url,
    }

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        text = " ".join(anchor.get_text(" ", strip=True).lower().split())
        full_url = absolute_url(SETTINGS.source_page_url, href)

        if "llcp2023xpt.zip" in href.lower() or "sas transport format" in text:
            discovered["brfss"] = full_url
        if "codebook23_llcp" in href.lower() or "2023 brfss codebook" in text:
            discovered["codebook"] = full_url

    return discovered


def _local_fallback(filename: str) -> Path | None:
    exact = SETTINGS.input_dir / filename
    if exact.exists():
        return exact
    matches = sorted(SETTINGS.input_dir.glob(f"{Path(filename).stem}*.zip"))
    return matches[0] if matches else None


def _collect_archive(
    storage: MinIOStorage,
    http: HttpClient,
    url: str,
    object_name: str,
    local_path: Path,
) -> dict:
    raw_bucket = SETTINGS.minio_bucket_raw

    if storage.object_exists(raw_bucket, object_name) and not SETTINGS.force_download:
        storage.download_file(raw_bucket, object_name, local_path)
        stat = storage.client.stat_object(raw_bucket, object_name)
        return {
            "url": url,
            "filename": Path(object_name).name,
            "size_bytes": stat.size,
            "sha256": "not_recomputed",
            "source": "raw_bucket",
        }

    if http.logger:
        http.logger.info(
            "Archive absente de RAW : téléchargement automatique depuis %s",
            url,
        )

    try:
        metadata = http.download(url, local_path)
        metadata["source"] = "official_website"
    except Exception as error:
        fallback = _local_fallback(local_path.name)
        if fallback is None:
            raise RuntimeError(
                f"Téléchargement impossible depuis {url}. "
                "Vérifiez la connexion internet et les URL dans le .env racine."
            ) from error
        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fallback, local_path)
        metadata = {
            "url": "local_fallback",
            "filename": local_path.name,
            "size_bytes": local_path.stat().st_size,
            "sha256": "not_recomputed",
            "source": "data/input",
        }

    storage.upload_file(local_path, raw_bucket, object_name)
    return metadata


def _prepare_source_page(storage: MinIOStorage, http: HttpClient) -> tuple[str, dict[str, str]]:
    raw_bucket = SETTINGS.minio_bucket_raw
    if storage.object_exists(raw_bucket, SETTINGS.raw_source_page_object) and not SETTINGS.force_download:
        storage.download_file(
            raw_bucket,
            SETTINGS.raw_source_page_object,
            SETTINGS.local_source_page,
        )
        html = SETTINGS.local_source_page.read_text(encoding="utf-8")
        return html, discover_source_urls(html)

    try:
        html = http.get_text(SETTINGS.source_page_url)
    except Exception as error:
        if http.logger:
            http.logger.warning(
                "Page annuelle indisponible, utilisation des URL de secours : %s",
                error,
            )
        return "", {
            "brfss": SETTINGS.brfss_fallback_url,
            "codebook": SETTINGS.codebook_fallback_url,
        }

    SETTINGS.local_source_page.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.local_source_page.write_text(html, encoding="utf-8")
    storage.upload_file(
        SETTINGS.local_source_page,
        raw_bucket,
        SETTINGS.raw_source_page_object,
    )
    return html, discover_source_urls(html)


def _prepare_xpt(storage: MinIOStorage) -> None:
    raw_bucket = SETTINGS.minio_bucket_raw
    if storage.object_exists(raw_bucket, SETTINGS.raw_xpt_object):
        storage.download_file(raw_bucket, SETTINGS.raw_xpt_object, SETTINGS.local_xpt)
        return

    storage.download_file(
        raw_bucket,
        SETTINGS.raw_brfss_zip_object,
        SETTINGS.local_brfss_zip,
    )
    extract_single_file(
        SETTINGS.local_brfss_zip,
        SETTINGS.local_xpt,
        (".xpt",),
    )
    storage.upload_file(SETTINGS.local_xpt, raw_bucket, SETTINGS.raw_xpt_object)


def _prepare_raw_parquet(storage: MinIOStorage) -> dict[str, int]:
    raw_bucket = SETTINGS.minio_bucket_raw
    if storage.object_exists(raw_bucket, SETTINGS.raw_parquet_object):
        storage.download_file(
            raw_bucket,
            SETTINGS.raw_parquet_object,
            SETTINGS.local_raw_parquet,
        )
        parquet = pq.ParquetFile(SETTINGS.local_raw_parquet)
        return {
            "rows": parquet.metadata.num_rows,
            "columns": len(parquet.schema_arrow.names),
        }

    conversion = xpt_to_parquet(SETTINGS.local_xpt, SETTINGS.local_raw_parquet)
    storage.upload_file(
        SETTINGS.local_raw_parquet,
        raw_bucket,
        SETTINGS.raw_parquet_object,
    )
    return conversion


def _prepare_codebook(storage: MinIOStorage) -> None:
    raw_bucket = SETTINGS.minio_bucket_raw
    if storage.object_exists(raw_bucket, SETTINGS.raw_codebook_html_object):
        storage.download_file(
            raw_bucket,
            SETTINGS.raw_codebook_html_object,
            SETTINGS.local_codebook_html,
        )
        return

    storage.download_file(
        raw_bucket,
        SETTINGS.raw_codebook_zip_object,
        SETTINGS.local_codebook_zip,
    )
    extract_single_file(
        SETTINGS.local_codebook_zip,
        SETTINGS.local_codebook_html,
        (".html", ".htm"),
    )
    storage.upload_file(
        SETTINGS.local_codebook_html,
        raw_bucket,
        SETTINGS.raw_codebook_html_object,
    )


def prepare_raw_zone(logger) -> RawZoneResult:
    """Télécharge, décompresse et documente les sources dans le bucket RAW."""
    storage = MinIOStorage(logger)
    storage.ensure_project_buckets()
    http = HttpClient(logger)

    _, source_urls = _prepare_source_page(storage, http)

    download_manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "landing_page": SETTINGS.source_page_url,
        "files": [],
    }
    download_manifest["files"].append(
        _collect_archive(
            storage,
            http,
            source_urls["brfss"],
            SETTINGS.raw_brfss_zip_object,
            SETTINGS.local_brfss_zip,
        )
    )
    download_manifest["files"].append(
        _collect_archive(
            storage,
            http,
            source_urls["codebook"],
            SETTINGS.raw_codebook_zip_object,
            SETTINGS.local_codebook_zip,
        )
    )

    _prepare_xpt(storage)
    conversion = _prepare_raw_parquet(storage)
    _prepare_codebook(storage)

    modalities = parse_codebook_html(SETTINGS.local_codebook_html)
    catalog = build_variable_catalog(modalities)
    selection = build_variable_selection(catalog)

    SETTINGS.local_codebook_catalog.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.local_selected_variables.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(SETTINGS.local_codebook_catalog, index=False)
    modalities.to_csv(SETTINGS.local_codebook_modalities, index=False)
    selection.to_csv(SETTINGS.local_selected_variables, index=False)

    storage.upload_file(
        SETTINGS.local_codebook_catalog,
        SETTINGS.minio_bucket_raw,
        SETTINGS.raw_codebook_catalog_object,
    )
    storage.upload_file(
        SETTINGS.local_codebook_modalities,
        SETTINGS.minio_bucket_raw,
        SETTINGS.raw_codebook_modalities_object,
    )

    download_manifest.update(
        {
            "raw_rows": conversion["rows"],
            "raw_columns": conversion["columns"],
            "codebook_variables": int(catalog["variable"].nunique()),
            "selected_variables": len(selection),
        }
    )
    write_json(download_manifest, SETTINGS.local_source_manifest)
    storage.upload_file(
        SETTINGS.local_source_manifest,
        SETTINGS.minio_bucket_raw,
        SETTINGS.raw_source_manifest_object,
    )

    return RawZoneResult(
        raw_parquet_path=SETTINGS.local_raw_parquet,
        variable_selection_path=SETTINGS.local_selected_variables,
        codebook_variable_count=int(catalog["variable"].nunique()),
        source_row_count=conversion["rows"],
        source_column_count=conversion["columns"],
        source_urls=source_urls,
    )
