#!/usr/bin/env python
"""AMI eval: how much of the score is turn length, and how good is each model at equal length?

In AMI, ends mostly follow short turns ("yeah, okay." then someone else talks)
and pauses sit inside long turns, so the length of the speech in the window
separates the classes on its own. A pooled AUC then mixes two things: whether
a model uses that prior, and whether it hears the end of the turn. This script
reports both:

    length only   AUC of the non-padded window length (shorter = end), no model
    pooled        model AUC on all windows
    per stratum   model AUC inside turn-length bins (0-1.5, 1.5-4, 4-8 s), where
                  length cannot help; the mean over bins is the length-controlled score

Scores come from runs/scores/<model>/ami-eval.npz (scripts/score_all.py --sets ami-eval).

Usage:
    python scripts/ami_length.py --models tail-swap smart-turn ami
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.cache import open_cache  # noqa: E402
from eot.metrics import auc_roc  # noqa: E402

BINS = [(0.0, 1.5), (1.5, 4.0), (4.0, 8.01)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["current", "gate-aug", "tail-swap", "smart-turn"])
    ap.add_argument("--cache", default=str(REPO_ROOT / "data" / "cache" / "ami-eval"))
    ap.add_argument("--json", default=str(REPO_ROOT / "runs" / "scores" / "ami-length.json"))
    args = ap.parse_args()

    c = open_cache(Path(args.cache))
    y = c.labels().astype(bool)
    mel = np.asarray(c.mel[:], dtype=np.float32)
    length = (mel.std(axis=1) > 1e-3).sum(axis=1) / 100.0  # seconds of non-padded audio
    out = {"n": int(len(y)), "ends": int(y.sum()),
           "median_length_ends_s": float(np.median(length[y])), "median_length_pauses_s": float(np.median(length[~y])),
           "auc_length_only": auc_roc(y, -length), "bins": [], "models": {}}
    print(f"ami-eval: {len(y):,} windows ({y.sum():,} end); median turn length end {out['median_length_ends_s']:.2f} s, "
          f"pause {out['median_length_pauses_s']:.2f} s")
    print(f"length only (shorter = end), no model: AUC {out['auc_length_only']:.3f}\n")
    masks = []
    for lo, hi in BINS:
        m = (length >= lo) & (length < hi)
        masks.append(m)
        out["bins"].append({"lo": lo, "hi": hi, "n": int(m.sum()), "ends": int(y[m].sum())})
    head = "".join(f"  {lo:g}-{hi:g}s (n={m.sum()}, {y[m].mean():.0%} end)" for (lo, hi), m in zip(BINS, masks))
    print(f"{'model':<14}{'pooled':>8}{head}   mean in bins")
    for key in args.models:
        f = REPO_ROOT / "runs" / "scores" / key / "ami-eval.npz"
        if not f.exists():
            print(f"{key:<14} missing {f}")
            continue
        p = np.load(f)["probs"]
        per = [auc_roc(y[m], p[m]) for m in masks]
        out["models"][key] = {"auc_pooled": auc_roc(y, p), "auc_per_bin": per, "auc_mean_in_bins": float(np.mean(per))}
        print(f"{key:<14}{out['models'][key]['auc_pooled']:>8.3f}" + "".join(f"{a:>{len(s)}.3f}" for a, s in
              zip(per, head.split("  ")[1:])) + f"   {np.mean(per):.3f}")
    Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nreport: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
