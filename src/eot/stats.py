"""Uncertainty for every reported number: confidence intervals and paired tests.

A metric computed on a finite test set is an estimate. Two models evaluated on
the same windows are compared with a *paired* test, because both see the same
easy and hard cases and most of the variation cancels.

Windows are not independent: one utterance yields several windows (its pauses
and its end), and they share speaker, channel and wording. Resampling single
windows would understate the spread. The bootstrap here therefore resamples
*clusters* (utterances, or speakers where that is the unit) with replacement.
It is implemented with multinomial weights on a fixed sort order, so each
replicate is O(n) and 2,000 replicates of a 100k-window set take seconds.

DeLong's test for two correlated AUCs is reported next to it as the textbook
reference [DeLong et al., 1988; fast form Sun & Xu, 2014]. It treats windows
as independent, so where clusters hold several windows it is optimistic; the
cluster bootstrap is the number to quote.

Score files (.npz), written by the evaluation scripts with --save-scores:
    labels   bool  [n]
    probs    float [n]
    cluster  str   [n]   resampling unit (utterance / speaker / clip id)
    group_*  str   [n]   optional breakdowns (language, kind, dataset, ...)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- score files


def save_scores(path: str | Path, labels, probs, cluster, groups: dict | None = None, **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "labels": np.asarray(labels, dtype=bool),
        "probs": np.asarray(probs, dtype=np.float64),
        "cluster": np.asarray(cluster).astype(str),
    }
    for name, values in (groups or {}).items():
        arrays[f"group_{name}"] = np.asarray(values).astype(str)
    for k, v in meta.items():
        arrays[f"meta_{k}"] = np.asarray(str(v))
    np.savez_compressed(path, **arrays)


@dataclass
class Scores:
    labels: np.ndarray
    probs: np.ndarray
    cluster: np.ndarray
    groups: dict[str, np.ndarray]
    meta: dict[str, str]

    def subset(self, mask: np.ndarray) -> "Scores":
        return Scores(self.labels[mask], self.probs[mask], self.cluster[mask],
                      {k: v[mask] for k, v in self.groups.items()}, self.meta)


def load_scores(path: str | Path) -> Scores:
    z = np.load(path, allow_pickle=False)
    groups = {k[6:]: z[k] for k in z.files if k.startswith("group_")}
    meta = {k[5:]: str(z[k]) for k in z.files if k.startswith("meta_")}
    return Scores(z["labels"].astype(bool), z["probs"].astype(np.float64), z["cluster"], groups, meta)


# --------------------------------------------------------------------------- weighted metrics
# All take a fixed ascending sort of the scores, so a bootstrap replicate only
# changes the weights. With unit weights they equal eot.metrics exactly.


class Sorted:
    """Scores sorted once; tie blocks found once."""

    def __init__(self, labels: np.ndarray, probs: np.ndarray):
        order = np.argsort(probs, kind="mergesort")
        self.order = order
        self.p = probs[order]
        self.y = labels[order]
        # start index of the tie block each element belongs to, and block ids
        new_block = np.empty(self.p.size, dtype=bool)
        new_block[0] = True
        new_block[1:] = self.p[1:] != self.p[:-1]
        self.block = np.cumsum(new_block) - 1
        self.n_blocks = int(self.block[-1]) + 1 if self.p.size else 0


def w_auc(s: Sorted, w: np.ndarray) -> float:
    """Weighted Mann-Whitney AUC, ties count one half."""
    wp = np.where(s.y, w, 0.0)
    wn = np.where(s.y, 0.0, w)
    P, N = wp.sum(), wn.sum()
    if P <= 0 or N <= 0:
        return float("nan")
    neg_in_block = np.bincount(s.block, weights=wn, minlength=s.n_blocks)
    pos_in_block = np.bincount(s.block, weights=wp, minlength=s.n_blocks)
    neg_below = np.cumsum(neg_in_block) - neg_in_block  # strictly lower blocks
    num = (pos_in_block * (neg_below + 0.5 * neg_in_block)).sum()
    return float(num / (P * N))


def w_fp_at_fn(s: Sorted, w: np.ndarray, max_fnr: float = 0.05) -> float:
    """Weighted FPR at the threshold that misses at most max_fnr of positives.

    Same rule as eot.metrics.fpr_at_fnr: the threshold is the lowest positive
    score such that the weight of positives strictly below it is <= max_fnr.
    """
    wp = np.where(s.y, w, 0.0)
    wn = np.where(s.y, 0.0, w)
    P, N = wp.sum(), wn.sum()
    if P <= 0 or N <= 0:
        return float("nan")
    pos_below = np.cumsum(wp) - wp  # positive weight strictly before each element
    ok = s.y & (w > 0) & (pos_below <= max_fnr * P + 1e-9)
    if not ok.any():
        return float("nan")
    k = np.flatnonzero(ok)[-1]
    thr = s.p[k]
    first = np.searchsorted(s.p, thr, side="left")  # negatives scored >= thr
    return float(wn[first:].sum() / N)


def w_ece(s: Sorted, w: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(s.p, edges[1:-1]), 0, bins - 1)
    W = np.bincount(idx, weights=w, minlength=bins)
    conf = np.bincount(idx, weights=w * s.p, minlength=bins)
    acc = np.bincount(idx, weights=w * s.y, minlength=bins)
    total = W.sum()
    m = W > 0
    return float((np.abs(acc[m] - conf[m]) / total).sum())


def w_nll(s: Sorted, w: np.ndarray) -> float:
    p = np.clip(s.p, 1e-7, 1 - 1e-7)
    ll = np.where(s.y, np.log(p), np.log(1 - p))
    return float(-(w * ll).sum() / w.sum())


METRICS = {"auc_roc": w_auc, "fp_at_5_fn": w_fp_at_fn, "ece": w_ece, "nll": w_nll}
HIGHER_IS_BETTER = {"auc_roc": True, "fp_at_5_fn": False, "ece": False, "nll": False}


# --------------------------------------------------------------------------- bootstrap


def cluster_weights(cluster: np.ndarray, reps: int, seed: int = 0):
    """Yield per-window weights for `reps` cluster-bootstrap replicates."""
    _, inv = np.unique(cluster, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        counts = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters))
        yield counts[inv].astype(np.float64)


@dataclass
class Interval:
    value: float
    lo: float
    hi: float

    def fmt(self, digits: int = 3, scale: float = 1.0) -> str:
        f = f"{{:.{digits}f}}"
        return f"{f.format(self.value * scale)} [{f.format(self.lo * scale)}, {f.format(self.hi * scale)}]"


@dataclass
class PairedDiff:
    diff: Interval  # b - a
    p_boot: float   # two-sided, cluster bootstrap
    p_delong: float | None = None  # AUC only


def bootstrap(models: dict[str, Scores], reps: int = 2000, seed: int = 0, alpha: float = 0.05,
              metrics: tuple[str, ...] = ("auc_roc", "fp_at_5_fn", "ece", "nll"),
              reference: str | None = None):
    """CIs per model and paired differences against `reference` (default: first).

    All models must score the same windows in the same order: checked on labels
    and clusters. Returns (intervals[model][metric], diffs[model][metric]).
    """
    names = list(models)
    ref = reference or names[0]
    base = models[ref]
    for name, m in models.items():
        if m.labels.shape != base.labels.shape or not np.array_equal(m.labels, base.labels) \
                or not np.array_equal(m.cluster, base.cluster):
            raise ValueError(f"{name}: not the same windows as {ref} (labels/cluster differ)")

    sorts = {n: Sorted(m.labels, m.probs) for n, m in models.items()}
    ones = np.ones(base.labels.size)
    point = {n: {k: METRICS[k](s, ones) for k in metrics} for n, s in sorts.items()}

    samples = {n: {k: np.empty(reps) for k in metrics} for n in names}
    for r, w in enumerate(cluster_weights(base.cluster, reps, seed)):
        for n, s in sorts.items():
            ws = w[s.order]
            for k in metrics:
                samples[n][k][r] = METRICS[k](s, ws)

    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    intervals = {n: {k: Interval(point[n][k], *np.nanpercentile(samples[n][k], [lo_q, hi_q]))
                     for k in metrics} for n in names}
    diffs: dict[str, dict[str, PairedDiff]] = {}
    for n in names:
        if n == ref:
            continue
        diffs[n] = {}
        for k in metrics:
            d = samples[n][k] - samples[ref][k]
            d = d[~np.isnan(d)]
            p = 2 * min((d <= 0).mean(), (d >= 0).mean())
            iv = Interval(point[n][k] - point[ref][k], *np.percentile(d, [lo_q, hi_q]))
            pd = PairedDiff(iv, float(min(1.0, p)))
            if k == "auc_roc":
                pd.p_delong = delong(base.labels, models[ref].probs, models[n].probs)[1]
            diffs[n][k] = pd
    return intervals, diffs


# --------------------------------------------------------------------------- DeLong


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = x.size
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong(labels: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> tuple[float, float]:
    """(AUC_b - AUC_a, two-sided p) for two models scored on the same windows."""
    labels = np.asarray(labels, dtype=bool)
    m, n = int(labels.sum()), int((~labels).sum())
    aucs, v10, v01 = [], [], []
    for p in (p_a, p_b):
        pos, neg = p[labels], p[~labels]
        tx, ty, tz = _midrank(pos), _midrank(neg), _midrank(np.concatenate([pos, neg]))
        aucs.append(tz[:m].sum() / (m * n) - (m + 1) / (2 * n))
        v10.append((tz[:m] - tx) / n)
        v01.append(1.0 - (tz[m:] - ty) / m)
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    diff = aucs[1] - aucs[0]
    if var <= 0:
        return float(diff), 1.0 if diff == 0 else 0.0
    z = diff / math.sqrt(var)
    return float(diff), float(math.erfc(abs(z) / math.sqrt(2)))
