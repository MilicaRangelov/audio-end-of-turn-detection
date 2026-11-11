#!/usr/bin/env python
"""Room-acoustics robustness: AUC and FP@5%FN per condition, and the paired drop from clean.

Reads runs/scores/<model>/rob-<source>-<condition>.npz (scripts/score_all.py
--sets rob). All conditions of a source hold the same windows, so one speaker
bootstrap (2000 replicates, the same resampled speakers for every model and
condition) gives:
    per model and condition   AUC and FP@5%FN with 95% CI
    drop                      condition - clean, paired, with CI; * = CI excludes 0
    drop vs reference model   (drop of model) - (drop of reference): is it more or less robust?

Decision rule for step 2 (fixed before running, PLAN-SIR-i-testovi.md T3):
training with room augmentation is worth it if the reference model (gate-aug)
loses significantly and more than 0.02 AUC in a moderate condition (rev-mid or
snr10) on Krisp or ET clean, or on the AMI table microphone.

Usage:
    python scripts/robustness_report.py --models gate-aug gate-aug-int8 smart-turn
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_cache_acoustic import CONDITIONS, cache_name  # noqa: E402
from eot.stats import Sorted, cluster_weights, load_scores, w_auc, w_fp_at_fn  # noqa: E402

SCORES = REPO_ROOT / "runs" / "scores"
MODERATE = {"krisp": ["rev-mid", "snr10"], "et-clean": ["rev-mid", "snr10"], "ami-eval": ["far"]}
MIN_DROP = 0.02


def ci(x: np.ndarray) -> tuple[float, float]:
    x = x[~np.isnan(x)]
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def run_source(source: str, models: list[str], reps: int, seed: int) -> dict | None:
    conds = CONDITIONS[source]
    ref_cond = conds[0]
    data = {}
    for m in models:
        for c in conds:
            f = SCORES / m / f"{cache_name(source, c)}.npz"
            if f.exists():
                data[(m, c)] = load_scores(f)
    have_models = [m for m in models if all((m, c) in data for c in conds)]
    missing = [m for m in models if m not in have_models]
    if missing:
        print(f"\n### {source}: incomplete scores for {missing} (run score_all.py --sets rob)")
    if not have_models:
        return None
    base = data[(have_models[0], ref_cond)]
    for key, s in data.items():
        if not (np.array_equal(s.labels, base.labels) and np.array_equal(s.cluster, base.cluster)):
            sys.exit(f"{key}: not the same windows as {(have_models[0], ref_cond)}")

    keys = [(m, c) for m in have_models for c in conds]
    sorts = {k: Sorted(data[k].labels, data[k].probs) for k in keys}
    ones = np.ones(base.labels.size)
    point = {k: (w_auc(sorts[k], ones), w_fp_at_fn(sorts[k], ones)) for k in keys}
    auc = {k: np.empty(reps) for k in keys}
    fp = {k: np.empty(reps) for k in keys}
    for r, w in enumerate(cluster_weights(base.cluster, reps, seed)):
        for k in keys:
            ws = w[sorts[k].order]
            auc[k][r] = w_auc(sorts[k], ws)
            fp[k][r] = w_fp_at_fn(sorts[k], ws)

    n, n_pos, n_cl = base.labels.size, int(base.labels.sum()), np.unique(base.cluster).size
    print(f"\n### {source}: {n:,} windows ({n_pos:,} end), {n_cl} speakers; reference condition {ref_cond}")
    out = {"n": n, "ends": n_pos, "speakers": int(n_cl), "models": {}, "vs_reference_model": {}}
    w = max(len(c) for c in conds) + 2
    for m in have_models:
        print(f"\n  {m}")
        print(f"    {'condition':<{w}}{'AUC [95% CI]':>24}{'drop vs ' + ref_cond:>32}{'FP@5%FN %':>20}{'change':>22}")
        out["models"][m] = {}
        for c in conds:
            k, k0 = (m, c), (m, ref_cond)
            a_lo, a_hi = ci(auc[k])
            rec = {"auc": point[k][0], "auc_ci": [a_lo, a_hi], "fp": point[k][1], "fp_ci": list(ci(fp[k]))}
            line = f"    {c:<{w}}{point[k][0]:>8.3f} [{a_lo:.3f}, {a_hi:.3f}]"
            if c != ref_cond:
                d = auc[k] - auc[k0]
                lo, hi = ci(d)
                dv = point[k][0] - point[k0][0]
                sig = lo > 0 or hi < 0
                df = fp[k] - fp[k0]
                flo, fhi = ci(df)
                fv = point[k][1] - point[k0][1]
                rec.update(drop=dv, drop_ci=[lo, hi], drop_sig=bool(sig), fp_change=fv, fp_change_ci=[flo, fhi])
                line += f"{dv:>+12.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if sig else ' '}"
                line += f"{point[k][1] * 100:>12.1f}{fv * 100:>+10.1f} [{flo * 100:+.1f}, {fhi * 100:+.1f}]"
            else:
                line += f"{'':>32}{point[k][1] * 100:>12.1f}"
            print(line)
            out["models"][m][c] = rec

    ref_model = have_models[0]
    if len(have_models) > 1:
        print(f"\n  drop of model minus drop of {ref_model} (positive = model loses less); * = CI excludes 0")
        for m in have_models[1:]:
            cells, out["vs_reference_model"][m] = [], {}
            for c in conds[1:]:
                dd = (auc[(m, c)] - auc[(m, ref_cond)]) - (auc[(ref_model, c)] - auc[(ref_model, ref_cond)])
                lo, hi = ci(dd)
                v = (point[(m, c)][0] - point[(m, ref_cond)][0]) - (point[(ref_model, c)][0] - point[(ref_model, ref_cond)][0])
                sig = lo > 0 or hi < 0
                out["vs_reference_model"][m][c] = {"diff": v, "ci": [lo, hi], "sig": bool(sig)}
                cells.append(f"{c} {v:+.3f}{'*' if sig else ''}")
            print(f"    {m:<16}" + "   ".join(cells))

    trig = []
    for c in MODERATE[source]:
        r = out["models"][ref_model].get(c)
        if r and r["drop_sig"] and r["drop"] < -MIN_DROP:
            trig.append(f"{c} {r['drop']:+.3f}")
    out["step2_triggered"] = bool(trig)
    print(f"\n  decision ({ref_model}, moderate {MODERATE[source]}): "
          + (f"STEP 2 - significant drop > {MIN_DROP}: {', '.join(trig)}" if trig
             else f"no significant drop > {MIN_DROP} -> robust here"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["gate-aug", "gate-aug-int8", "smart-turn"],
                    help="first one is the reference model")
    ap.add_argument("--sources", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=str(SCORES / "robustness.json"))
    args = ap.parse_args()

    result = {"models": args.models, "reps": args.reps, "sources": {}}
    for s in args.sources:
        r = run_source(s, args.models, args.reps, args.seed)
        if r is not None:
            result["sources"][s] = r
    triggered = [s for s, r in result["sources"].items() if r["step2_triggered"]]
    print("\nOVERALL: " + (f"step 2 (training with room augmentation) - triggered on {triggered}" if triggered
                           else "no source triggered step 2"))
    Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"report: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
