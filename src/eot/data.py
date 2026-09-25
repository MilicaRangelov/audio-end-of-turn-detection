"""Streaming reader for the parquet corpora.

Audio arrives as FLAC bytes inside a struct column, so decoding dominates the
cost. Decoding runs in a thread pool because soundfile releases the GIL.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from eot.audio import decode, fit_window


@dataclass
class Batch:
    audio: np.ndarray  # [batch, WINDOW_SAMPLES] float32
    labels: np.ndarray  # [batch] bool
    meta: dict[str, np.ndarray]  # column name -> [batch] values


def parquet_files(root: str | Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no .parquet under {root}")
    return files


def iter_batches(
    root: str | Path,
    label_column: str,
    meta_columns: tuple[str, ...] = (),
    batch_size: int = 64,
    align: str = "right",
    pad_side: str | None = None,
    normalize: bool = False,
    limit: int | None = None,
    workers: int = 8,
) -> Iterator[Batch]:
    """Yield fixed-window batches, decoding audio in parallel."""
    columns = ["audio", label_column, *meta_columns]
    seen = 0

    def prepare(raw: bytes) -> np.ndarray:
        return fit_window(decode(raw), align=align, pad_side=pad_side, normalize=normalize)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for path in parquet_files(root):
            parquet = pq.ParquetFile(path)
            for table in parquet.iter_batches(batch_size=batch_size, columns=columns):
                blobs = [row["bytes"] for row in table.column("audio").to_pylist()]
                audio = np.stack(list(pool.map(prepare, blobs)))
                labels = np.asarray(table.column(label_column).to_pylist(), dtype=bool)
                meta = {
                    c: np.asarray(
                        ["" if v is None else v for v in table.column(c).to_pylist()]
                    )
                    for c in meta_columns
                }
                yield Batch(audio=audio, labels=labels, meta=meta)

                seen += labels.size
                if limit is not None and seen >= limit:
                    return
