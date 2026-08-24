"""Accès minimal au stockage MinIO."""

from pathlib import Path
import shutil

from minio import Minio


class MinioStorage:
    def __init__(self, endpoint: str, access_key: str, secret_key: str, secure: bool):
        self.client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
        )

    def download_prefix(self, bucket: str, prefix: str, destination: Path) -> int:
        if not self.client.bucket_exists(bucket):
            raise FileNotFoundError(f"Bucket MinIO absent : {bucket}")

        normalized_prefix = prefix.strip("/") + "/"
        objects = [
            item for item in self.client.list_objects(bucket, prefix=normalized_prefix, recursive=True)
            if item.object_name.endswith(".parquet")
        ]
        if not objects:
            raise FileNotFoundError(
                f"Aucun fichier Parquet trouvé dans minio://{bucket}/{prefix}"
            )

        if destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True, exist_ok=True)

        for item in objects:
            relative = item.object_name[len(normalized_prefix):]
            local_path = destination / relative
            local_path.parent.mkdir(parents=True, exist_ok=True)
            self.client.fget_object(bucket, item.object_name, str(local_path))
        return len(objects)
