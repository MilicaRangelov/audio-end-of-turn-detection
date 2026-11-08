#!/usr/bin/env python
"""Confidence intervals and paired tests from saved per-window scores.

Reads runs/scores/<model>/<set>.npz (scripts/score_all.py). For one test set it
prints, per model, AUC-ROC, FP@5%FN, ECE and NLL with 95% cluster-bootstrap
intervals, and for every model the paired difference to the reference model
(the first one): the difference with its 95% interval, the bootstrap p-value
and, for AUC, DeLong's p-value.

Reading the output: a difference whose interval contains 0 is not shown to be
real on this test set. DeLong treats windows as independent, so it is printed
for reference only; the bootstrap resamples whole utterances (or speakers).

--group language repeats everything inside each language; --pool puts named
groups together (e.g. seen vs unseen languages).

Usage:
    python scripts/compare_scores.py --set et-clean --models current seed0 seed2 gate-aug
    python scripts/compare_scores.py --set scicom-test13 --models current --group language \\
        --pool seen=en,pl,ru,es,zh unseen=de,fr,it,pt,ja,ko,th,tr
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.stats import HIGHER_IS_BETTER, bootstrap, load_scores  # noqa: E402

SCORES = REPO_ROOT / "runs" / "scores"
METRICS = ("auc_roc", "fp_at_5_fn", "ece", "nll")
LABEL = {"auc_roc": "AUC-ROC", "fp_at_5_fn": "FP@5%FN %", "ece": "ECE", "nll": "NLL"}
SCALE = {"auc_roc": 1.0, "fp_at_5_fn": 100.0, "ece": 1.0, "nll": 1.0}
DIGITS = {"auc_roc": 3, "fp_at_5_fn": 1, "ece": 3, "nll": 3}


def report(title: str, models: dict, reps: int, seed: int) -> dict:
    first = next(iter(models.values()))
    n, n_pos, n_cl = first.labels.size, int(first.labels.sum()), np.unique(first.cluster).size
    print(f"\n### {title}   n={n:,} windows ({n_pos:,} end / {n - n_pos:,} pause), {n_cl:,} clusters")
    intervals, diffs = bootstrap(models, reps=reps, seed=seed, metrics=METRICS)
    w = max(len(m) for m in models) + 2
    head = f"{'model':<{w}}" + "".join(f"{LABEL[k]:>26}" for k in METRICS)
    print(head + "\n" + "-" * len(head))
    for name in models:
        print(f"{name:<{w}}" + "".join(f"{intervals[name][k].fmt(DIGITS[k], SCALE[k]):>26}" for k in METRICS))
    out = {"n": n, "n_positive": n_pos, "clusters": int(n_cl),
           "intervals": {m: {k: vars(v) for k, v in iv.items()} for m, iv in intervals.items()}, "diffs": {}}
    if diffs:
        ref = next(iter(models))
        print(f"\npaired difference vs {ref} (model - {ref}); * = 95% interval excludes 0")
        for name, d in diffs.items():
            cells = []
            for k in METRICS:
                iv = d[k].diff
                sig = "*" if iv.lo > 0 or iv.hi < 0 else " "
                better = (iv.value > 0) == HIGHER_IS_BETTER[k]
                tag = ("better" if better else "worse") if sig == "*" else "n.s."
                cells.append(f"{iv.fmt(DIGITS[k], SCALE[k])}{sig} {tag:<6} p={d[k].p_boot:.3f}")
            print(f"  {name}")
            for k, c in zip(METRICS, cells):
                extra = f"  DeLong p={d[k].p_delong:.2g}" if d[k].p_delong is not None else ""
                print(f"      {LABEL[k]:<10} {c}{extra}")
            out["diffs"][name] = {k: {"diff": vars(d[k].diff), "p_boot": d[k].p_boot, "p_delong": d[k].p_delong}
                                  for k in METRICS}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", required=True, help="test set name (file stem under runs/scores/<model>/)")
    parser.add_argument("--models", nargs="+", required=True, help="first one is the reference")
    parser.add_argument("--group", default=None, help="also report inside each value of this group (e.g. language)")
    parser.add_argument("--pool", nargs="*", default=[], help="name=v1,v2,... pooled groups (needs --group)")
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", default=None, help="default runs/scores/compare-<set>.json")
    args = parser.parse_args()

    t0 = time.time()
    models = {}
    for m in args.models:
        path = SCORES / m / f"{args.set}.npz"
        if not path.exists():
            sys.exit(f"{path} missing - run scripts/score_all.py --models {m} --sets {args.set}")
        models[m] = load_scores(path)

    result = {"set": args.set, "models": args.models, "reps": args.reps,
              "all": report(f"{args.set}: all", models, args.reps, args.seed), "groups": {}}

    if args.group:
        values = next(iter(models.values())).groups.get(args.group)
        if values is None:
            sys.exit(f"no group '{args.group}' in the score files")
        subsets = {str(v): values == v for v in sorted(set(values.tolist()))}
        for spec in args.pool:
            name, members = spec.split("=", 1)
            subsets[name] = np.isin(values, members.split(","))
        for key, mask in subsets.items():
            sub = {m: s.subset(mask) for m, s in models.items()}
            first = next(iter(sub.values()))
            if first.labels.all() or not first.labels.any():
                print(f"\n### {args.group}={key}: one class only, skipped")
                continue
            result["groups"][key] = report(f"{args.set}: {args.group}={key}", sub, args.reps, args.seed)

    out = Path(args.json or SCORES / f"compare-{args.set}.json")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nreport: {out}   ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
