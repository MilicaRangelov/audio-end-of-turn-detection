"""PyTorch datasets over one or more mel caches."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from eot.cache import Cache, open_cache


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

    def column(self, name: str) -> np.ndarray:
        return self.cache.column(name)


class MultiCacheDataset(Dataset):
    """Several caches addressed as one, with a `corpus` column added.

    Rows are laid out cache by cache, so a global index maps to exactly one
    (cache, local row). Index columns are concatenated in the same order, which
    keeps `column(name)[rows]` valid for grouped metrics across corpora.
    """

    def __init__(self, caches: list[Cache], names: list[str] | None = None):
        if not caches:
            raise ValueError("no caches given")
        self.caches = caches
        self.names = names or [c.root.name for c in caches]
        self.sizes = [len(c) for c in caches]
        self.offsets = np.cumsum([0, *self.sizes])
        self._labels = np.concatenate([c.labels() for c in caches])
        self._corpus = np.concatenate(
            [np.full(n, name) for n, name in zip(self.sizes, self.names)]
        )

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def _locate(self, i: int) -> tuple[int, int]:
        k = int(np.searchsorted(self.offsets, i, side="right") - 1)
        return k, i - int(self.offsets[k])

    def __getitem__(self, i: int):
        k, local = self._locate(int(i))
        mel = torch.from_numpy(np.asarray(self.caches[k].mel[local], dtype=np.float32))
        return mel, torch.tensor(float(self._labels[i])), int(i)

    def column(self, name: str) -> np.ndarray:
        if name == "corpus":
            return self._corpus
        return np.concatenate([c.column(name) for c in self.caches])

    def labels(self) -> np.ndarray:
        return self._labels

    def mixture_weights(self, shares: list[float] | None) -> np.ndarray | None:
        """Per-row sampling weights that give each corpus a target batch share.

        With `shares=None` the natural proportions apply and no sampler is
        needed - a plain shuffle already draws each corpus in proportion to its
        size. Passing shares is the point of this class: a corpus that is 13% of
        the rows contributes 13% of the gradient signal unless it is oversampled.
        """
        if shares is None:
            return None
        if len(shares) != len(self.caches):
            raise ValueError(f"need {len(self.caches)} shares, got {len(shares)}")
        shares = np.asarray(shares, dtype=np.float64)
        if (shares <= 0).any():
            raise ValueError("shares must be positive")
        shares = shares / shares.sum()
        # Uniform within a corpus, so the corpus total matches its target share.
        return np.concatenate(
            [np.full(n, s / n) for n, s in zip(self.sizes, shares)]
        )

    def describe(self) -> str:
        parts = []
        for name, n, cache in zip(self.names, self.sizes, self.caches):
            pos = int(cache.labels().sum())
            parts.append(f"{name} {n:,} ({pos / max(n, 1) * 100:.0f}% pos)")
        return " + ".join(parts)


def open_datasets(paths: list[str | Path]) -> MultiCacheDataset:
    caches = [open_cache(p) for p in paths]
    return MultiCacheDataset(caches, [Path(p).name for p in paths])
