#!/usr/bin/env python
"""How sensitive is the model to the exact moment it is called?

The model is trained on windows cut DECISION_DELAY_S (200 ms) after speech
stops, and the runtime is supposed to call it at that instant. A real VAD will
not hit 200 ms exactly - it fires early or late by tens of milliseconds. This
script measures what that costs, on identical windows cut at several delays.

Two questions, answered separately:

  1. Ranking. AUC-ROC and FP@5%FN at each delay, with the threshold re-tuned
     for that delay. Tells how much information the model has at each instant.

  2. Deployment. The threshold is tuned ONCE, at --ref-delay, and then held
     fixed while the call time drifts. This is what a deployed system does, so
     its FPR / FNR are the numbers that describe robustness to VAD timing.
     "flips" is the share of windows whose decision differs from the decision
     at the reference delay.

Pairing: the sweep caches are built with the same seed and --min-pause 0.4, so
window selection does not depend on the delay and every cache holds the same
windows in the same order. The script verifies this. Windows whose silence is
shorter than the largest delay are dropped, because past the end of the
silence the cut no longer means "delay after speech stop".

Usage:
    python scripts/delay_sensitivity.py --checkpoint runs/<run>/best.pt --build
    python scripts/delay_sensitivity.py --checkpoint runs/a/best.pt runs/b/best.pt
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eot.cache import open_cache  # noqa: E402
from eot.metrics import evaluate  # noqa: E402
from eval_cache import score_checkpoint  # noqa: E402

CACHE = REPO_ROOT / "data" / "cache"
PAIR_KEYS = ("utterance", "kind", "speech_end_s")


def cache_name(prefix: str, delay: float) -> str:
    # matches the existing sweep-d0.0 / sweep-d0.2 / sweep-d0.4 naming
    return f"{prefix}{delay:g}" if delay != int(delay) else f"{prefix}{delay:.1f}"


def build(name: str, delay: float, args) -> None:
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "build_cache.py"),
           "--name", name, "--split", "validation", "--languages", *args.languages,
           "--per-class", str(args.per_class), "--delay", str(delay),
           "--min-pause", str(args.min_pause), "--seed", "0"]
    print(f"building {name}: {' '.join(cmd[2:])}", flush=True)
    subprocess.run(cmd, check=True)


def check_pairing(caches: dict, ref: float) -> None:
    ref_cache = caches[ref]
    for delay, cache in caches.items():
        m = cache.meta
        if m.get("min_pause_s", 0) < max(caches):
            sys.exit(f"{cache.root.name}: built with --min-pause {m.get('min_pause_s')}; "
                     f"needs >= {max(caches)} so selection is delay-independent")
        for key in PAIR_KEYS:
            a, b = ref_cache.column(key), cache.column(key)
            if a.shape != b.shape or not np.array_equal(a, b):
                sys.exit(f"{cache.root.name} does not hold the same windows as "
                         f"{ref_cache.root.name} (column {key}) - rebuild it")
        # end_s should sit exactly `delay` after speech_end_s
        gap = cache.column("end_s") - cache.column("speech_end_s")
        if np.abs(gap - delay).max() > 1e-3:
            sys.exit(f"{cache.root.name}: cut is not {delay}s after speech end")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", nargs="+", required=True)
    parser.add_argument("--delays", type=float, nargs="+",
                        default=[0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4])
    parser.add_argument("--ref-delay", type=float, default=0.2,
                        help="delay the threshold is tuned at (the trained delay)")
    parser.add_argument("--prefix", default="sweep-d")
    parser.add_argument("--languages", nargs="+", default=["en", "es"])
    parser.add_argument("--per-class", type=int, default=2000)
    parser.add_argument("--min-pause", type=float, default=0.4)
    parser.add_argument("--build", action="store_true", help="build any missing sweep cache")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--json", default=str(REPO_ROOT / "runs" / "delay-sensitivity.json"))
    args = parser.parse_args()

    delays = sorted(set(args.delays) | {args.ref_delay})
    t0 = time.time()

    caches = {}
    for d in delays:
        name = cache_name(args.prefix, d)
        if not (CACHE / name / "meta.json").exists():
            if not args.build:
                sys.exit(f"missing cache {name} - rerun with --build")
            build(name, d, args)
        caches[d] = open_cache(CACHE / name)
    check_pairing(caches, args.ref_delay)

    ref = caches[args.ref_delay]
    labels = ref.labels().astype(bool)
    keep = ref.column("pause_s") >= max(delays)
    languages = ref.column("language")[keep]
    labels = labels[keep]
    print(f"\n{keep.size:,} paired windows, {int((~keep).sum()):,} dropped (silence shorter than "
          f"{max(delays)}s) -> {keep.sum():,} used: {int(labels.sum()):,} end-of-turn / "
          f"{int((~labels).sum()):,} pause\n")

    report = {"delays": delays, "ref_delay": args.ref_delay, "windows": int(keep.sum()),
              "caches": [c.root.name for c in caches.values()], "models": {}}

    for ckpt in args.checkpoint:
        probs = {d: score_checkpoint(ckpt, c.mel, args.batch)[keep] for d, c in caches.items()}
        ref_res = evaluate(labels, probs[args.ref_delay])
        thr = ref_res.threshold_at_5_fn
        ref_decision = probs[args.ref_delay] >= thr

        print(f"model: {ckpt}")
        print(f"threshold fixed at {args.ref_delay:.2f}s: {thr:.3f}  (gives 5% FN there)\n")
        print(f"{'':>8}{'  re-tuned per delay':<24}{'  threshold fixed at ' + format(args.ref_delay, '.2f') + 's':<34}")
        head = (f"{'delay':>8}{'AUC-ROC':>10}{'FP@5FN':>10}{'':>4}"
                f"{'FPR %':>9}{'FNR %':>9}{'flips %':>10}   AUC-ROC per language")
        print(head)
        print("-" * (len(head) + 10))

        rows = {}
        for d in delays:
            p = probs[d]
            res = evaluate(labels, p, groups={"language": languages})
            dec = p >= thr
            fpr = float(dec[~labels].mean())
            fnr = float((~dec[labels]).mean())
            flips = float((dec != ref_decision).mean())
            per_lang = {k.split("=", 1)[1]: g.auc_roc for k, g in res.groups.items()}
            mark = "  <- trained" if d == args.ref_delay else ""
            lang_txt = "  ".join(f"{k} {v:.3f}" for k, v in sorted(per_lang.items()))
            print(f"{d:>7.2f}s{res.auc_roc:>10.3f}{res.fp_at_5_fn * 100:>9.1f}%{'':>4}"
                  f"{fpr * 100:>9.1f}{fnr * 100:>9.1f}{flips * 100:>10.1f}   {lang_txt}{mark}")
            rows[f"{d:.2f}"] = {"auc_roc": res.auc_roc, "auc_pr": res.auc_pr,
                                "fp_at_5_fn": res.fp_at_5_fn, "fixed_threshold_fpr": fpr,
                                "fixed_threshold_fnr": fnr, "flips": flips,
                                "auc_roc_by_language": per_lang}
        print()
        report["models"][ckpt] = {"threshold": thr, "by_delay": rows}

    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {out}   ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
