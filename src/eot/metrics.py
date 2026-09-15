"""Evaluation metrics for end-of-turn detection.

Two families of numbers live here, and they answer different questions.

Threshold metrics (accuracy, precision, recall, FPR, FNR at 0.5) exist so our
results can be compared line-for-line with published benchmarks.

Threshold-free metrics are the ones that actually matter for this task. The two
errors are not symmetric: a false endpoint cuts the user off mid-sentence, while
a missed endpoint only adds delay. So the headline metric is FP@5%FN - the
false-positive rate once the threshold is tuned to miss at most 5% of real
endpoints - together with calibration, since a threshold that does not transfer
across languages is not usable in a deployed system.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


@dataclass
class Result:
    n: int
    n_positive: int
    n_negative: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    fpr: float
    fnr: float
    auc_roc: float
    auc_pr: float
    fp_at_5_fn: float
    threshold_at_5_fn: float
    ece: float
    groups: dict[str, "Result"] = field(default_factory=dict)

    def row(self, label: str, width: int = 22) -> str:
        return (
            f"{label:<{width}}{self.n:>8,}{self.accuracy * 100:>10.2f}"
            f"{self.precision:>11.3f}{self.recall:>8.3f}{self.f1:>7.3f}"
            f"{self.fpr * 100:>9.2f}{self.fnr * 100:>9.2f}"
            f"{self.fp_at_5_fn * 100:>11.2f}{self.auc_pr:>8.3f}{self.auc_roc:>8.3f}"
            f"{self.n_positive / self.n * 100:>7.0f}"
        )


HEADER = (
    f"{'group':<22}{'n':>8}{'acc %':>10}{'prec':>11}{'recall':>8}"
    f"{'f1':>7}{'FPR %':>9}{'FNR %':>9}{'FP@5FN':>11}{'AUC-PR':>8}{'AUC-ROC':>8}{'pos %':>7}"
)


def auc_roc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney U statistic, with ties given half credit."""
    pos, neg = scores[labels], scores[~labels]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1, dtype=np.float64)
    # Average the ranks inside each tied block so ties score 0.5.
    sorted_scores = scores[order]
    start = 0
    for i in range(1, sorted_scores.size + 1):
        if i == sorted_scores.size or sorted_scores[i] != sorted_scores[start]:
            if i - start > 1:
                ranks[order[start:i]] = ranks[order[start:i]].mean()
            start = i
    rank_sum = ranks[labels].sum()
    return float((rank_sum - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def auc_pr(labels: np.ndarray, scores: np.ndarray) -> float:
    """Average precision: sum of precision at each recall step."""
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    hits = labels[order]
    tp = np.cumsum(hits)
    precision = tp / np.arange(1, hits.size + 1)
    return float((precision * hits).sum() / labels.sum())


def fpr_at_fnr(labels: np.ndarray, scores: np.ndarray, max_fnr: float = 0.05) -> tuple[float, float]:
    """Lowest achievable FPR while keeping FNR at or below `max_fnr`.

    Returns (fpr, threshold). The threshold is the score at which the decision
    is made, so it can be carried straight into deployment.
    """
    pos, neg = scores[labels], scores[~labels]
    if pos.size == 0 or neg.size == 0:
        return float("nan"), float("nan")
    # Accepting the lowest-scoring (1 - max_fnr) share of positives fixes FNR.
    k = int(np.floor(max_fnr * pos.size))
    threshold = np.sort(pos)[k] if k < pos.size else np.inf
    fpr = float((neg >= threshold).mean())
    return fpr, float(threshold)


def expected_calibration_error(labels: np.ndarray, probs: np.ndarray, bins: int = 15) -> float:
    """Gap between confidence and accuracy, averaged over equal-width bins."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(probs, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if not mask.any():
            continue
        total += mask.mean() * abs(labels[mask].mean() - probs[mask].mean())
    return float(total)


def evaluate(
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
    groups: dict[str, np.ndarray] | None = None,
) -> Result:
    """Full metric set for one population, optionally broken down by group."""
    labels = np.asarray(labels, dtype=bool)
    probs = np.asarray(probs, dtype=np.float64)
    predicted = probs >= threshold

    tp = int((predicted & labels).sum())
    fp = int((predicted & ~labels).sum())
    fn = int((~predicted & labels).sum())
    tn = int((~predicted & ~labels).sum())

    def safe(num: int, den: int) -> float:
        return float(num / den) if den else float("nan")

    fp5, thr5 = fpr_at_fnr(labels, probs)
    precision = safe(tp, tp + fp)
    recall = safe(tp, tp + fn)

    result = Result(
        n=labels.size,
        n_positive=int(labels.sum()),
        n_negative=int((~labels).sum()),
        accuracy=safe(tp + tn, labels.size),
        precision=precision,
        recall=recall,
        f1=safe(2 * tp, 2 * tp + fp + fn),
        fpr=safe(fp, fp + tn),
        fnr=safe(fn, fn + tp),
        auc_roc=auc_roc(labels, probs),
        auc_pr=auc_pr(labels, probs),
        fp_at_5_fn=fp5,
        threshold_at_5_fn=thr5,
        ece=expected_calibration_error(labels, probs),
    )

    for name, values in (groups or {}).items():
        values = np.asarray(values)
        for key in sorted(set(values.tolist())):
            mask = values == key
            if mask.sum() < 2:
                continue
            result.groups[f"{name}={key}"] = evaluate(labels[mask], probs[mask], threshold)
    return result
