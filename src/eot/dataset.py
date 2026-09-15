"""PyTorch dataset over a mel cache."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from eot.cache import Cache


class CacheDataset(Dataset):
    """Rows of a cache as (mel float32 [80, 800], label float, row index).

    The row index lets the training loop look up language or any other index
    column for grouped metrics without copying strings through the loader.
    """

    def __init__(self, cache: Cache, rows: np.ndarray | None = None):
        self.cache = cache
        self.rows = np.arange(len(cache)) if rows is None else np.asarray(rows)
        self._labels = cache.labels()

    def __len__(self) -> int:
        return self.rows.size

    def __getitem__(self, i: int):
        r = int(self.rows[i])
        mel = torch.from_numpy(np.asarray(self.cache.mel[r], dtype=np.float32))
        return mel, torch.tensor(float(self._labels[r])), r
