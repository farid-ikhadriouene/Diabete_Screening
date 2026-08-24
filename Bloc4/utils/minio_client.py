"""Client MinIO simple utilisé par le pipeline de données du Bloc 4."""

from __future__ import annotations

from pathlib import Path

from minio import Minio
from minio.error import S3Error

from config import (
    MINIO_ACCESS_KEY,
    MINIO_BUCKET_INTERIM,
    MINIO_BUCKET_PROCESSED,
    MINIO_BUCKET_RAW,
    MINIO_ENDPOINT,
    MINIO_SECRET_KEY,
    MINIO_SECURE,
)


class MinIOStorage:
    """Regroupe les opérations MinIO nécessaires au Bloc 4."""

    def __init__(self, logger=None):
        self.logger = logger
        self.client = Minio(
            endpoint=MINIO_ENDPOINT,
            access_key=MINIO_ACCESS_KEY,
            secret_key=MINIO_SECRET_KEY,
            secure=MINIO_SECURE,
        )

    def ensure_project_buckets(self) -> None:
        for bucket in (
            MINIO_BUCKET_RAW,
            MINIO_BUCKET_INTERIM,
            MINIO_BUCKET_PROCESSED,
        ):
            if not self.client.bucket_exists(bucket):
                self.client.make_bucket(bucket)
                if self.logger:
                    self.logger.info("Bucket créé : %s", bucket)

    def object_exists(self, bucket: str, object_name: str) -> bool:
        try:
            self.client.stat_object(bucket, object_name)
            return True
        except S3Error as error:
            if error.code in {"NoSuchKey", "NoSuchObject", "NoSuchBucket"}:
                return False
            raise

    def upload_file(self, local_path: Path, bucket: str, object_name: str) -> str:
        local_path = Path(local_path)
        self.client.fput_object(bucket, object_name, str(local_path))
        uri = f"minio://{bucket}/{object_name}"
        if self.logger:
            self.logger.info("Objet chargé : %s", uri)
        return uri

    def download_file(self, bucket: str, object_name: str, local_path: Path) -> Path:
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self.client.fget_object(bucket, object_name, str(local_path))
        if self.logger:
            self.logger.info("Objet téléchargé : minio://%s/%s", bucket, object_name)
        return local_path
