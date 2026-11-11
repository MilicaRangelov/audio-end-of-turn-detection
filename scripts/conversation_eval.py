#!/usr/bin/env python
"""T1: one real-conversation test set from Krisp + AMI eval, with speaker-level intervals.

Krisp alone has 30 speakers, so a paired AUC difference below about 0.05 is
not detectable on it. AMI eval adds 12 more people (ES2004, IS1009, TS3003,
4 participants each, the same persons across the a-d meetings). This script
puts both sets together and asks how much that helps.

Clusters are persons: Krisp speaker ids, and AMI global speaker names (the
score files store meeting.agent, which counts one person four times; that is
mapped back to the person here). The bootstrap is stratified: in every
replicate it resamples speakers with replacement inside Krisp and inside AMI
separately, so both sets keep their size.

Metrics per replicate:
    krisp, ami      AUC on each set
    ami_len         AMI AUC inside turn-length bins (0-1.5, 1.5-4, 4-8 s), mean over bins
    mean            (AUC krisp + AUC ami) / 2       -- primary, fixed before running
    mean_len        (AUC krisp + ami_len) / 2       -- added after the first run, see below
    pooled          AUC over all windows of both sets
    fp_mean         (FP@5%FN krisp + FP@5%FN ami) / 2

"mean" is primary because the pooled AUC also compares Krisp windows with AMI
windows, so it rewards a model whose score level differs between the sets
(and AMI's turn-length prior), which is not end-of-turn detection.

After the first run "mean" turned out to be dominated by the AMI length
confound (ends follow short turns; models not trained on AMI score below 0.5
there, scripts/ami_length.py), so mean_len, which removes that prior, is
reported next to it. It was not fixed before running and is labelled so.

Power: for each paired difference the bootstrap SD gives the smallest true
difference detectable with 80% power at alpha 0.05, MDE = 2.8 * SD. This is
printed for Krisp alone and for the merged metric.

Usage:
    python scripts/conversation_eval.py --models tail-swap gate-aug ami current smart-turn
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot import ami  # noqa: E402
from eot.cache import open_cache  # noqa: E402
from eot.stats import Sorted, load_scores, w_auc, w_fp_at_fn  # noqa: E402

SCORES = REPO_ROOT / "runs" / "scores"
SETS = ("krisp-0.2", "ami-eval")
METRICS = ("krisp", "ami", "ami_len", "mean", "mean_len", "pooled", "fp_mean")
HIGHER = {"krisp": True, "ami": True, "ami_len": True, "mean": True, "mean_len": True, "pooled": True,
          "fp_mean": False}
BINS = [(0.0, 1.5), (1.5, 4.0), (4.0, 8.01)]
SCALE = {"fp_mean": 100.0}
Z_POWER = 1.96 + 0.84  # two-sided alpha 0.05, power 0.80


def ami_person(cluster: np.ndarray) -> np.ndarray:
    names = {(s.meeting, s.agent): s.global_name for s in ami.speakers()}
    out = []
    for c in cluster:
        meeting, agent = str(c).split(".")
        out.append(names[(meeting, agent)])
    return np.array(out)


def load(model: str):
    k = load_scores(SCORES / model / "krisp-0.2.npz")
    a = load_scores(SCORES / model / "ami-eval.npz")
    return k, a


def stratum_weights(clusters: list[np.ndarray], reps: int, seed: int):
    """Per replicate, one weight vector per stratum (speakers resampled inside each)."""
    rng = np.random.default_rng(seed)
    invs = []
    for c in clusters:
        _, inv = np.unique(c, return_inverse=True)
        invs.append(inv)
    for _ in range(reps):
        ws = []
        for inv in invs:
            n = int(inv.max()) + 1
            counts = rng.multinomial(n, np.full(n, 1.0 / n))
            ws.append(counts[inv].astype(np.float64))
        yield ws


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="first one is the reference")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=str(SCORES / "conversation.json"))
    args = ap.parse_args()

    data = {m: load(m) for m in args.models}
    ref = args.models[0]
    k0, a0 = data[ref]
    for m, (k, a) in data.items():
        if not (np.array_equal(k.labels, k0.labels) and np.array_equal(a.labels, a0.labels)
                and np.array_equal(k.cluster, k0.cluster) and np.array_equal(a.cluster, a0.cluster)):
            sys.exit(f"{m}: not the same windows as {ref}")
    k_cl = k0.cluster.astype(str)
    a_cl = ami_person(a0.cluster)
    y_pool = np.concatenate([k0.labels, a0.labels])
    print(f"krisp: {k0.labels.size:,} windows, {np.unique(k_cl).size} speakers | "
          f"ami-eval: {a0.labels.size:,} windows, {np.unique(a_cl).size} persons "
          f"(score files: {np.unique(a0.cluster).size} meeting.agent clusters)")

    mel = np.asarray(open_cache(REPO_ROOT / "data" / "cache" / "ami-eval").mel[:], dtype=np.float32)
    length = (mel.std(axis=1) > 1e-3).sum(axis=1) / 100.0  # seconds of non-padded audio
    if length.size != a0.labels.size:
        sys.exit("ami-eval cache and score files differ in size")
    bins = [np.flatnonzero((length >= lo) & (length < hi)) for lo, hi in BINS]

    sorts = {}
    for m, (k, a) in data.items():
        sorts[m] = (Sorted(k.labels, k.probs), Sorted(a.labels, a.probs),
                    Sorted(y_pool, np.concatenate([k.probs, a.probs])),
                    [(b, Sorted(a.labels[b], a.probs[b])) for b in bins])

    def metrics(m, wk, wa):
        sk, sa, sp, sb = sorts[m]
        ak, aa = w_auc(sk, wk[sk.order]), w_auc(sa, wa[sa.order])
        al = float(np.mean([w_auc(s, wa[b][s.order]) for b, s in sb]))
        wp = np.concatenate([wk, wa])
        return {"krisp": ak, "ami": aa, "ami_len": al, "mean": (ak + aa) / 2, "mean_len": (ak + al) / 2,
                "pooled": w_auc(sp, wp[sp.order]),
                "fp_mean": (w_fp_at_fn(sk, wk[sk.order]) + w_fp_at_fn(sa, wa[sa.order])) / 2}

    ones_k, ones_a = np.ones(k0.labels.size), np.ones(a0.labels.size)
    point = {m: metrics(m, ones_k, ones_a) for m in args.models}
    samples = {m: {x: np.empty(args.reps) for x in METRICS} for m in args.models}
    for r, (wk, wa) in enumerate(stratum_weights([k_cl, a_cl], args.reps, args.seed)):
        for m in args.models:
            for x, v in metrics(m, wk, wa).items():
                samples[m][x][r] = v

    def fmt(v, lo, hi, x):
        s = SCALE.get(x, 1.0)
        d = 1 if x in SCALE else 3
        return f"{v * s:.{d}f} [{lo * s:.{d}f}, {hi * s:.{d}f}]"

    out = {"reference": ref, "reps": args.reps, "n_krisp": int(k0.labels.size), "n_ami": int(a0.labels.size),
           "speakers_krisp": int(np.unique(k_cl).size), "persons_ami": int(np.unique(a_cl).size),
           "models": {}, "diffs": {}}
    w = max(map(len, args.models)) + 2
    print(f"\n{'model':<{w}}" + "".join(f"{x:>22}" for x in METRICS))
    for m in args.models:
        cells, rec = [], {}
        for x in METRICS:
            lo, hi = np.nanpercentile(samples[m][x], [2.5, 97.5])
            rec[x] = {"value": point[m][x], "lo": float(lo), "hi": float(hi)}
            cells.append(f"{fmt(point[m][x], lo, hi, x):>22}")
        out["models"][m] = rec
        print(f"{m:<{w}}" + "".join(cells))

    print(f"\npaired difference vs {ref} (model - {ref}); * = 95% interval excludes 0; "
          f"MDE = 2.8 x bootstrap SD (80% power)")
    for m in args.models[1:]:
        out["diffs"][m] = {}
        print(f"  {m}")
        for x in METRICS:
            d = samples[m][x] - samples[ref][x]
            d = d[~np.isnan(d)]
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
            diff = point[m][x] - point[ref][x]
            sd = float(d.std(ddof=1))
            sig = lo > 0 or hi < 0
            tag = (("better" if (diff > 0) == HIGHER[x] else "worse") if sig else "n.s.")
            s = SCALE.get(x, 1.0)
            print(f"      {x:<8} {fmt(diff, lo, hi, x)}{'*' if sig else ' '} {tag:<6} p={p:.3f}  "
                  f"SD={sd * s:.3f}  MDE={Z_POWER * sd * s:.3f}")
            out["diffs"][m][x] = {"diff": diff, "lo": float(lo), "hi": float(hi), "p_boot": p,
                                  "sd": sd, "mde": Z_POWER * sd}

    out["summary"] = {f"median_mde_{x}": float(np.median([out["diffs"][m][x]["mde"] for m in args.models[1:]]))
                      for x in ("krisp", "mean", "mean_len")}
    print("\nmedian MDE (AUC) over the comparisons: "
          + ", ".join(f"{k[11:]} {v:.3f}" for k, v in out["summary"].items()))
    Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"report: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
