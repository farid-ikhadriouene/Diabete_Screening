"""Accès en lecture au dataset PROCESSED produit par le Bloc 1."""

from pathlib import Path
import shutil
import time

from minio import Minio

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

    def download_prefix(
        self,
        bucket: str,
        prefix: str,
        destination: Path,
        refresh: bool = True,
    ) -> Path:
        if not self.client.bucket_exists(bucket):
            raise FileNotFoundError(f"Bucket MinIO absent : {bucket}")

        objects = [
            item for item in self.client.list_objects(
                bucket, prefix=prefix, recursive=True
            )
            if item.object_name.endswith(".parquet")
        ]
        if not objects:
            raise FileNotFoundError(
                f"Aucun fichier Parquet trouvé dans minio://{bucket}/{prefix}"
            )

        if refresh and destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True, exist_ok=True)

        for item in objects:
            relative = item.object_name[len(prefix):].lstrip("/")
            local_path = destination / relative
            local_path.parent.mkdir(parents=True, exist_ok=True)
            self.client.fget_object(bucket, item.object_name, str(local_path))
            if self.logger:
                self.logger.info("Téléchargé : %s", item.object_name)
        return destination
