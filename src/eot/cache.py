"""On-disk feature cache: a memmapped fp16 mel tensor plus a row index.

Layout of data/cache/<name>/:
    mel.npy         float16 [N, N_MELS, WINDOW_FRAMES], memmapped
    index.parquet   one row per window (language, label, kind, utterance, ...)
    meta.json       parameters the cache was built with

Training reads rows by integer position; the index is how those positions are
selected, filtered and traced back to source audio.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from eot.config import N_MELS, WINDOW_FRAMES

INDEX_SCHEMA = pa.schema(
    [
        ("row", pa.int64()),
        ("language", pa.string()),
        ("label", pa.int8()),
        ("kind", pa.string()),
        ("utterance", pa.string()),
        ("source_file", pa.string()),
        ("source_row", pa.int64()),
        ("end_s", pa.float32()),
        ("speech_end_s", pa.float32()),
        ("pause_s", pa.float32()),
    ]
)


@dataclass
class Cache:
    root: Path
    mel: np.memmap
    index: pa.Table
    meta: dict

    def __len__(self) -> int:
        return self.mel.shape[0]

    def labels(self) -> np.ndarray:
        return self.index.column("label").to_numpy().astype(np.int64)

    def column(self, name: str) -> np.ndarray:
        return self.index.column(name).to_numpy(zero_copy_only=False)


def open_cache(root: str | Path) -> Cache:
    root = Path(root)
    mel = np.load(root / "mel.npy", mmap_mode="r")
    index = pq.read_table(root / "index.parquet")
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    if mel.shape[0] != index.num_rows:
        raise ValueError(f"{root}: mel has {mel.shape[0]} rows but index has {index.num_rows}")
    return Cache(root=root, mel=mel, index=index, meta=meta)


def create_mel(root: Path, n_rows: int) -> np.memmap:
    root.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(
        root / "mel.npy", mode="w+", dtype=np.float16, shape=(n_rows, N_MELS, WINDOW_FRAMES)
    )
