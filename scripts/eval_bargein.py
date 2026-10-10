#!/usr/bin/env python
"""Barge-in: when the user speaks over the bot, should the bot stop?

While the bot is talking, user speech is either a backchannel ("mhm", "right")
- the bot should keep talking - or an intervention: an explicit "stop / wait"
(Easy-Turn `wait`), or the user simply taking the turn (`complete`, or
`incomplete` - a real turn the user has started and paused in). The question
is how far the end-of-turn model, never trained on `wait` and never trained for
this decision, gets as a barge-in filter, and what it needs besides.

Three policies, all evaluated when the user's speech stops + 200 ms (the same
moment the end-of-turn model always decides at):

    eot        stop if calibrated P(end of turn) >= the deployment threshold
               (Platt, 5% FN on validation; <run>/calibration.json)
    duration   stop if the user spoke for >= D seconds, D = 95th percentile of
               backchannel duration on et-val2 (5% false stops there)
    hybrid     eot OR duration

and two threshold-free scores per contrast: AUC of the model probability and
AUC of duration alone. Duration is the obvious baseline - backchannels are
short - so the model is only useful for barge-in where it adds to it.

Recording conditions are a trap here. Easy-Turn's `wait` training shards are
synthetic (TTS, near-silent noise floor, loud), the backchannels are real
conversation. So every contrast is reported where the channel is matched:

    official synthetic   wait vs backchannel, both TTS (official test set)
    official real        wait (1 speaker!) vs backchannel, both real, 50 + 50
    large, raw           TTS wait (test split, 3.9k) vs real backchannel (2.3k)
    large, matched       same, wait loudness + noise matched to real clips

Usage:
    python scripts/eval_bargein.py --checkpoint runs/clean-seed1/best.pt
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

from calibrate import cached_logits  # noqa: E402
from eot.cache import open_cache  # noqa: E402
from eot.metrics import auc_roc, sigmoid  # noqa: E402

CACHE = REPO_ROOT / "data" / "cache"
STOP_KINDS = ("wait", "complete", "incomplete")


class Scored:
    """One cache with calibrated probabilities and durations."""

    def __init__(self, name: str, model: Path, entry: str, eval_dir: Path, cal: dict, batch: int):
        cache = open_cache(CACHE / name)
        z = cached_logits(model, entry, name, eval_dir, batch)
        self.p = sigmoid(cal["scale"] * z + cal["bias"])
        self.kind = cache.column("kind")
        self.source = np.array([s.split("/", 1)[-1] for s in cache.column("source_file")])
        self.duration = cache.column("speech_end_s").astype(np.float64)

    def mask(self, kind: str, source: str | None = None) -> np.ndarray:
        m = self.kind == kind
        return m & (self.source == source) if source else m


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--entry", default="pytorch", help="calibration.json entry")
    parser.add_argument("--official", default="et-official-all", help="official test set, all 4 classes")
    parser.add_argument("--real", default="et-test2", help="real complete/incomplete/backchannel, test split")
    parser.add_argument("--wait", default="et-wait-test", help="TTS wait clips, test split")
    parser.add_argument("--wait-matched", default="et-wait-test-m", help="same, --match-channel")
    parser.add_argument("--val", default="et-val2", help="sets the duration threshold D")
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()

    model = Path(args.checkpoint)
    run = model.parent
    eval_dir = run / "eval"
    calibration = json.loads((run / "calibration.json").read_text(encoding="utf-8"))[args.entry]
    cal = calibration["platt"]
    thr = cal["threshold_5fn"]

    def scored(name: str) -> Scored:
        return Scored(name, model, args.entry, eval_dir, cal, args.batch)

    val = scored(args.val)
    d_thr = float(np.percentile(val.duration[val.mask("backchannel")], 95))
    official, real, wait, wait_m = (scored(n) for n in (args.official, args.real, args.wait, args.wait_matched))

    # (group, label, Scored, mask)
    pops = []
    for tag, group in (("synthetic", "official synthetic"), ("real", "official real")):
        prefix = {"wait": "wait", "backchannel": "bc", "complete": "complete", "incomplete": "incomplete"}
        for kind in ("backchannel",) + STOP_KINDS:
            pops.append((group, kind, official, official.mask(kind, f"{prefix[kind]}_test_{tag}")))
    pops.append(("large (test split)", "backchannel", real, real.mask("backchannel")))
    pops.append(("large (test split)", "wait (TTS raw)", wait, wait.mask("wait")))
    pops.append(("large (test split)", "wait (TTS matched)", wait_m, wait_m.mask("wait")))
    pops.append(("large (test split)", "complete", real, real.mask("complete")))
    pops.append(("large (test split)", "incomplete", real, real.mask("incomplete")))

    print(f"model {model}  calibration '{args.entry}' platt: P(end) threshold {thr:.3f}")
    print(f"duration threshold D = {d_thr:.2f}s (95th pct of backchannel duration, {args.val})\n")
    print("stop rate = share of clips where the bot stops. Backchannel rows: lower is better "
          "(false barge-in). Other rows: higher is better.\n")
    head = f"{'group':<20}{'user said':<20}{'n':>6}{'dur med':>9}{'P med':>7}{'eot %':>8}{'dur %':>8}{'hybrid %':>10}"
    print(head + "\n" + "-" * len(head))

    report = {"threshold_p": thr, "threshold_duration_s": d_thr, "populations": {}, "contrasts": {}}
    last = None
    for group, label, s, m in pops:
        if group != last and last is not None:
            print()
        last = group
        if not m.any():
            print(f"{group:<20}{label:<20}{0:>6}  (no clips - cache missing this population?)")
            continue
        p, d = s.p[m], s.duration[m]
        eot, dur = p >= thr, d >= d_thr
        row = {"n": int(m.sum()), "duration_median": float(np.median(d)), "p_median": float(np.median(p)),
               "stop_eot": float(eot.mean()), "stop_duration": float(dur.mean()), "stop_hybrid": float((eot | dur).mean())}
        report["populations"][f"{group} / {label}"] = row
        print(f"{group:<20}{label:<20}{row['n']:>6}{row['duration_median']:>8.2f}s{row['p_median']:>7.2f}"
              f"{row['stop_eot'] * 100:>8.1f}{row['stop_duration'] * 100:>8.1f}{row['stop_hybrid'] * 100:>10.1f}")

    # Threshold-free: each "should stop" population against the backchannels of its own group.
    print(f"\nAUC against the backchannels of the same group (1.0 = perfectly separated, 0.5 = chance)\n")
    head = f"{'group':<20}{'stop class':<20}{'model':>8}{'duration':>10}"
    print(head + "\n" + "-" * len(head))
    by_group: dict[str, list] = {}
    for group, label, s, m in pops:
        by_group.setdefault(group, []).append((label, s, m))
    for group, items in by_group.items():
        bc = next((s, m) for label, s, m in items if label == "backchannel")
        for label, s, m in items:
            if label == "backchannel" or not m.any() or not bc[1].any():
                continue
            y = np.r_[np.ones(m.sum(), bool), np.zeros(bc[1].sum(), bool)]
            a_model = auc_roc(y, np.r_[s.p[m], bc[0].p[bc[1]]])
            a_dur = auc_roc(y, np.r_[s.duration[m], bc[0].duration[bc[1]]])
            report["contrasts"][f"{group} / {label}"] = {"auc_model": a_model, "auc_duration": a_dur}
            print(f"{group:<20}{label:<20}{a_model:>8.3f}{a_dur:>10.3f}")

    out = eval_dir / "bargein.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nreport: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
