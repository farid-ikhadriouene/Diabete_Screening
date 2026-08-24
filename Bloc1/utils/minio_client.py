"""Client MinIO utilisé par les trois zones du Data Lake."""

from pathlib import Path
import time

from minio import Minio
from minio.error import S3Error

from config import SETTINGS


class MinIOStorage:
    def __init__(self, logger=None) -> None:
        self.logger = logger
        self.client = Minio(
            endpoint=SETTINGS.minio_endpoint,
            access_key=SETTINGS.minio_access_key,
            secret_key=SETTINGS.minio_secret_key,
            secure=SETTINGS.minio_secure,
        )
        self._wait_until_available()

    def _wait_until_available(self, attempts: int = 30, delay: int = 2) -> None:
        last_error = None
        for _ in range(attempts):
            try:
                self.client.list_buckets()
                return
            except Exception as error:
                last_error = error
                time.sleep(delay)
        raise ConnectionError(f"MinIO indisponible : {last_error}")

    def ensure_bucket(self, bucket: str) -> None:
        if not self.client.bucket_exists(bucket):
            self.client.make_bucket(bucket)
            if self.logger:
                self.logger.info("Bucket créé : %s", bucket)

    def ensure_project_buckets(self) -> None:
        for bucket in (
            SETTINGS.minio_bucket_raw,
            SETTINGS.minio_bucket_interim,
            SETTINGS.minio_bucket_processed,
        ):
            self.ensure_bucket(bucket)

    def object_exists(self, bucket: str, object_name: str) -> bool:
        self.ensure_bucket(bucket)
        try:
            self.client.stat_object(bucket, object_name)
            return True
        except S3Error as error:
            if error.code in {"NoSuchKey", "NoSuchObject", "NoSuchBucket"}:
                return False
            raise

    def upload_file(self, local_path: Path, bucket: str, object_name: str) -> str:
        self.ensure_bucket(bucket)
        self.client.fput_object(bucket, object_name, str(local_path))
        if self.logger:
            self.logger.info("Objet chargé : minio://%s/%s", bucket, object_name)
        return f"minio://{bucket}/{object_name}"

    def download_file(self, bucket: str, object_name: str, local_path: Path) -> Path:
        self.ensure_bucket(bucket)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self.client.fget_object(bucket, object_name, str(local_path))
        return local_path

    def upload_directory(self, directory: Path, bucket: str, prefix: str) -> list[str]:
        if not directory.exists():
            raise FileNotFoundError(f"Répertoire absent : {directory}")

        uploaded = []
        for file_path in sorted(directory.rglob("*")):
            if file_path.is_file() and not file_path.name.startswith("."):
                relative = file_path.relative_to(directory).as_posix()
                uploaded.append(
                    self.upload_file(file_path, bucket, f"{prefix}/{relative}")
                )
        return uploaded

    def remove_prefix(self, bucket: str, prefix: str) -> None:
        self.ensure_bucket(bucket)
        for item in self.client.list_objects(bucket, prefix=prefix, recursive=True):
            self.client.remove_object(bucket, item.object_name)

    def list_objects(self, bucket: str, prefix: str = "") -> list[dict]:
        self.ensure_bucket(bucket)
        return [
            {
                "name": item.object_name,
                "size": item.size,
                "last_modified": str(item.last_modified),
            }
            for item in self.client.list_objects(
                bucket,
                prefix=prefix,
                recursive=True,
            )
        ]
