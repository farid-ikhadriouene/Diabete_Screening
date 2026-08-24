"""Conversion progressive du fichier XPT complet vers Parquet."""

from pathlib import Path
from typing import Iterator

import pandas as pd

from config import SETTINGS


def iter_xpt(path: Path, chunk_size: int | None = None) -> Iterator[pd.DataFrame]:
    yield from pd.read_sas(
        path,
        format="xport",
        encoding="latin-1",
        chunksize=chunk_size or SETTINGS.xpt_chunk_size,
    )


def xpt_to_parquet(xpt_path: Path, parquet_path: Path) -> dict[str, int]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    row_count = 0
    column_count = 0

    try:
        for chunk in iter_xpt(xpt_path):
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(
                    parquet_path,
                    table.schema,
                    compression="snappy",
                )
                column_count = len(chunk.columns)
            writer.write_table(table)
            row_count += len(chunk)
    finally:
        if writer is not None:
            writer.close()

    if writer is None:
        raise ValueError(f"Le fichier XPT est vide : {xpt_path}")

    return {"rows": row_count, "columns": column_count}
