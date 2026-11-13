#!/usr/bin/env python
"""Compare training RECIPES (several seeds each) from saved score files.

Reads runs/scores/<model>/<set>.npz written by score_all.py and prints, per
recipe, AUC-ROC and FP@5%FN of every seed plus the mean and the seed spread.
No bootstrap: across recipes the seed spread is the larger noise source
(Krisp moved 0.69-0.77 between seeds of one recipe).

Usage:
    python scripts/recipe_report.py --recipe gate-aug=gate-aug-s0,gate-aug,gate-aug-s2 ^
        --recipe combo=combo-s0,combo-s1,combo-s2 --sets krisp-0.2 et-clean scicom-test13
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SCORES = Path(__file__).resolve().parents[1] / "runs" / "scores"


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = y.astype(bool)
    pos, neg = p[y], np.sort(p[~y])
    lt = np.searchsorted(neg, pos, "left")
    le = np.searchsorted(neg, pos, "right")
    return float((lt + 0.5 * (le - lt)).sum() / (len(pos) * len(neg)))


def fp_at_5_fn(y: np.ndarray, p: np.ndarray) -> float:
    y = y.astype(bool)
    return float((p[~y] >= np.quantile(p[y], 0.05)).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", action="append", required=True, metavar="NAME=KEY,KEY,...",
                    help="recipe name and its seed models (score folder names), repeatable")
    ap.add_argument("--sets", nargs="+", default=["krisp-0.2", "et-clean", "scicom-test13"])
    ap.add_argument("--json", default=None, help="also write the table here")
    args = ap.parse_args()

    out = {}
    for spec in args.recipe:
        name, keys = spec.split("=", 1)
        keys = keys.split(",")
        out[name] = {}
        print(f"\n== {name}: {', '.join(keys)}")
        print(f"{'set':<28}{'AUC per seed':<26}{'mean':>7}{'spread':>8}   {'FP@5%FN per seed':<20}{'mean':>6}")
        for s in args.sets:
            aucs, fps = [], []
            for k in keys:
                f = SCORES / k / f"{s}.npz"
                if not f.exists():
                    aucs.append(np.nan)
                    fps.append(np.nan)
                    continue
                z = np.load(f, allow_pickle=True)
                y, p = np.asarray(z["labels"]), np.asarray(z["probs"], dtype=float)
                aucs.append(auc(y, p))
                fps.append(fp_at_5_fn(y, p))
            a, fp = np.array(aucs), np.array(fps)
            out[name][s] = {"auc": aucs, "fp_at_5_fn": fps, "auc_mean": float(np.nanmean(a)) if np.isfinite(a).any() else None}
            a_txt = " ".join("  -  " if np.isnan(v) else f"{v:.3f}" for v in a)
            f_txt = " ".join(" - " if np.isnan(v) else f"{v * 100:3.0f}" for v in fp)
            ok = np.isfinite(a)
            mean = f"{a[ok].mean():.3f}" if ok.any() else "-"
            spread = f"{a[ok].max() - a[ok].min():.3f}" if ok.sum() > 1 else "-"
            fmean = f"{np.nanmean(fp) * 100:.1f}" if ok.any() else "-"
            print(f"{s:<28}{a_txt:<26}{mean:>7}{spread:>8}   {f_txt:<20}{fmean:>6}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nwritten {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
