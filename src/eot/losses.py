"""Training losses that aim at the deployment operating point, FP@5%FN.

FP@5%FN = share of pauses (label 0) that score at or above the score of the
5th-percentile end (label 1). It depends only on how the LOWEST-scoring ends
rank against the pauses. Plain BCE weighs every window the same, so most of
its gradient goes to windows that are already far from that point.

Two variants (P2 in PLAN-SIR-i-testovi.md):

wbce  Class-weighted BCE. Pauses get weight `pause_weight` (a cut-in costs
      more than a late answer; 2.0 = the 2:1 cost used by the adapt rule).
      Normalised by the mean weight, so the learning rate keeps its scale.
      This mainly moves the decision threshold; whether it also improves the
      RANKING near 5% FN is what the test measures.

pauc  BCE + lam * pairwise partial-AUC surrogate. Per batch, the hardest
      `frac` of the ends (lowest logits) are paired with every pause, and each
      pair pays a squared hinge max(0, margin - (s_end - s_pause))^2. That is
      the one-way partial AUC restricted to high recall (Yang & Ying, OPAUC
      family): it only pushes pauses below the ends the threshold will sit on.
      BCE stays in the sum so the probabilities remain usable (Platt is fitted
      afterwards anyway).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def weighted_bce(logits: torch.Tensor, y: torch.Tensor, pause_weight: float) -> torch.Tensor:
    w = torch.where(y >= 0.5, torch.ones_like(y), torch.full_like(y, pause_weight))
    per = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (w * per).sum() / w.sum()


def pauc_hinge(logits: torch.Tensor, y: torch.Tensor, frac: float, margin: float) -> torch.Tensor:
    """Squared-hinge pairwise loss between the hardest `frac` of ends and all pauses.

    Returns 0 (with a graph) when the batch lacks either class.
    """
    pos = logits[y >= 0.5]
    neg = logits[y < 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.sum() * 0.0
    k = max(1, math.ceil(frac * pos.numel()))
    hard_pos = torch.topk(pos, k, largest=False).values  # lowest-scoring ends
    diff = hard_pos[:, None] - neg[None, :]  # [k, n_neg]
    return F.relu(margin - diff).pow(2).mean()


def training_loss(logits: torch.Tensor, y: torch.Tensor, kind: str, *, pause_weight: float = 2.0,
                  pauc_weight: float = 1.0, pauc_frac: float = 0.2, pauc_margin: float = 1.0) -> torch.Tensor:
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(logits, y)
    if kind == "wbce":
        return weighted_bce(logits, y, pause_weight)
    if kind == "pauc":
        return F.binary_cross_entropy_with_logits(logits, y) + pauc_weight * pauc_hinge(logits, y, pauc_frac, pauc_margin)
    raise ValueError(f"unknown loss {kind!r}")
