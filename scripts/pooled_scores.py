#!/usr/bin/env python
"""One global number per model over all test sets at once, with 95% intervals.

The per-set tables (compare_scores.py) answer "how good is the model on set X".
This script answers "how good is the model over everything we test on", in three
ways, because a plain pool is dominated by the largest set (Scicom test is ~60 %
of all windows):

  pooled   all windows together, every window weight 1 -> one threshold for all
           sets (FP@5%FN); mostly reflects Scicom test and the Smart Turn set
  equal    all windows together, but each set's windows carry equal total weight
           -> still one threshold for all sets, no set dominates
  macro    the per-set metric averaged over sets (each set has its own threshold)

Intervals come from a cluster bootstrap that resamples clusters (utterances or
speakers, as in the per-set files) *inside each set*, so set sizes stay fixed.
Paired differences are against the first model; * = 95% interval excludes 0.

Reads runs/scores/<model>/<set>.npz (score_all.py). Italian is dropped from
Scicom test by default (known data artefact: near-digital-silence ends);
--keep-italian keeps it.

Usage:
    python scripts/pooled_scores.py
    python scripts/pooled_scores.py --models small-s0 base-s1 pauc-s2 smart-turn --reps 2000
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

from eot.stats import HIGHER_IS_BETTER, METRICS, Sorted, load_scores  # noqa: E402

SCORES = REPO_ROOT / "runs" / "scores"
DEFAULT_MODELS = ["small-s0", "base-s1", "pauc-s2", "smart-turn"]
DEFAULT_SETS = ["scicom-test13", "smart-turn", "et-clean", "et-official", "krisp-0.2", "ami-eval"]
USE = ("auc_roc", "fp_at_5_fn")
LABEL = {"auc_roc": "AUC-ROC", "fp_at_5_fn": "FP@5%FN %"}
SCALE = {"auc_roc": 1.0, "fp_at_5_fn": 100.0}
DIGITS = {"auc_roc": 3, "fp_at_5_fn": 1}
VIEWS = ("pooled", "equal", "macro")


def load(models, sets, keep_italian):
    """Per set: labels, prefixed clusters, probs per model (same windows checked)."""
    data, missing = {}, []
    for s in sets:
        per = {}
        for m in models:
            p = SCORES / m / f"{s}.npz"
            if not p.exists():
                missing.append((m, s))
                continue
            per[m] = load_scores(p)
        if len(per) < len(models):
            continue
        ref = per[models[0]]
        for m, sc in per.items():
            if not (np.array_equal(sc.labels, ref.labels) and np.array_equal(sc.cluster, ref.cluster)):
                sys.exit(f"{m} / {s}: not the same windows as {models[0]}")
        mask = np.ones(ref.labels.size, dtype=bool)
        if s.startswith("scicom") and not keep_italian and "language" in ref.groups:
            mask = ref.groups["language"] != "it"
        data[s] = {
            "labels": ref.labels[mask],
            "cluster": np.char.add(f"{s}|", ref.cluster[mask].astype(str)),
            "probs": {m: per[m].probs[mask] for m in models},
        }
    if missing:
        lines = "\n".join(f"  {m:<12} {s}" for m, s in missing)
        need_m = sorted({m for m, _ in missing})
        need_s = sorted({s for _, s in missing})
        sys.exit(f"missing score files:\n{lines}\nrun: .venv\\Scripts\\python.exe scripts\\score_all.py "
                 f"--models {' '.join(need_m)} --sets {' '.join(need_s)}")
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="first one is the reference")
    ap.add_argument("--sets", nargs="+", default=DEFAULT_SETS)
    ap.add_argument("--keep-italian", action="store_true")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=str(SCORES / "pooled-all.json"))
    args = ap.parse_args()
    t0 = time.time()

    data = load(args.models, args.sets, args.keep_italian)
    sets = list(data)
    sizes = {s: data[s]["labels"].size for s in sets}
    labels = np.concatenate([data[s]["labels"] for s in sets])
    set_id = np.concatenate([np.full(sizes[s], i) for i, s in enumerate(sets)])
    total = labels.size
    # equal view: each set's windows sum to total/len(sets)
    eq_factor = np.array([total / len(sets) / sizes[s] for s in sets])[set_id]
    offsets = np.cumsum([0] + [sizes[s] for s in sets])

    print(f"{len(sets)} sets, {total:,} windows ({int(labels.sum()):,} end)")
    for s in sets:
        print(f"  {s:<14} {sizes[s]:>7,} windows  {100 * sizes[s] / total:5.1f} %  "
              f"{np.unique(data[s]['cluster']).size:>6,} clusters")

    pooled_sort = {m: Sorted(labels, np.concatenate([data[s]["probs"][m] for s in sets])) for m in args.models}
    set_sort = {m: {s: Sorted(data[s]["labels"], data[s]["probs"][m]) for s in sets} for m in args.models}
    inv = {s: np.unique(data[s]["cluster"], return_inverse=True)[1] for s in sets}

    def evaluate(w):
        out = {}
        for m in args.models:
            ps = pooled_sort[m]
            wq = w * eq_factor
            r = {}
            for k in USE:
                per_set = [METRICS[k](set_sort[m][s], w[offsets[i]:offsets[i + 1]][set_sort[m][s].order])
                           for i, s in enumerate(sets)]
                r[("pooled", k)] = METRICS[k](ps, w[ps.order])
                r[("equal", k)] = METRICS[k](ps, wq[ps.order])
                r[("macro", k)] = float(np.mean(per_set))
                for s, v in zip(sets, per_set):
                    r[(s, k)] = v
            out[m] = r
        return out

    point = evaluate(np.ones(total))
    keys = list(point[args.models[0]])
    samples = {m: {key: np.empty(args.reps) for key in keys} for m in args.models}
    rng = np.random.default_rng(args.seed)
    for r in range(args.reps):
        parts = []
        for s in sets:
            n_cl = int(inv[s].max()) + 1
            parts.append(rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl))[inv[s]].astype(np.float64))
        res = evaluate(np.concatenate(parts))
        for m in args.models:
            for key in keys:
                samples[m][key][r] = res[m][key]
        if (r + 1) % 200 == 0:
            print(f"  bootstrap {r + 1}/{args.reps}  ({time.time() - t0:.0f}s)", flush=True)

    def ci(x):
        x = x[~np.isnan(x)]
        return [float(v) for v in np.percentile(x, [2.5, 97.5])]

    ref = args.models[0]
    result = {"models": args.models, "sets": sets, "sizes": sizes, "reps": args.reps,
              "italian_dropped": not args.keep_italian, "views": {}}
    w = max(len(m) for m in args.models) + 2
    for view in VIEWS + tuple(sets):
        print(f"\n### {view}")
        print(f"{'model':<{w}}" + "".join(f"{LABEL[k]:>26}" for k in USE)
              + "".join(f"{'vs ' + ref + ' ' + LABEL[k]:>34}" for k in USE))
        result["views"][view] = {}
        for m in args.models:
            row, entry = f"{m:<{w}}", {}
            for k in USE:
                v, (lo, hi) = point[m][(view, k)], ci(samples[m][(view, k)])
                f = f"{{:.{DIGITS[k]}f}}"
                row += f"{f.format(v * SCALE[k]) + ' [' + f.format(lo * SCALE[k]) + ', ' + f.format(hi * SCALE[k]) + ']':>26}"
                entry[k] = {"value": v, "lo": lo, "hi": hi}
            for k in USE:
                if m == ref:
                    row += f"{'':>34}"
                    continue
                d = samples[m][(view, k)] - samples[ref][(view, k)]
                d = d[~np.isnan(d)]
                dv = point[m][(view, k)] - point[ref][(view, k)]
                lo, hi = np.percentile(d, [2.5, 97.5])
                sig = lo > 0 or hi < 0
                tag = ("better" if (dv > 0) == HIGHER_IS_BETTER[k] else "worse") if sig else "n.s."
                f = f"{{:+.{DIGITS[k]}f}}"
                cell = f"{f.format(dv * SCALE[k])} [{f.format(lo * SCALE[k])}, {f.format(hi * SCALE[k])}]{'*' if sig else ' '} {tag}"
                row += f"{cell:>34}"
                entry[f"diff_{k}"] = {"value": float(dv), "lo": float(lo), "hi": float(hi), "significant": bool(sig)}
            print(row)
            result["views"][view][m] = entry

    Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nreport: {args.json}   ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
