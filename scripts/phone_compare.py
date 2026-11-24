#!/usr/bin/env python
"""Compare the models on labelled phone sessions (Android app + label_session.py).

Every pause the app saw was scored at speech end + 0.2 s by the deciding model
(event) and by the other models ("probe" records), so all models are judged on
exactly the same pauses. The truth comes from the labels:
    end_of_turn right / hold wrong  -> finished
    end_of_turn wrong / hold right  -> not finished
Only first-check decisions with the bot silent count (as label_session --report).

Statistics: eot.stats paired cluster bootstrap (resampling unit = one user TURN,
i.e. all pauses since the speech_start that opened it, because pauses of the
same turn share wording and voice) and DeLong as the textbook reference.

Usage:
    python scripts/phone_compare.py runs/phone/<s1> runs/phone/<s2> ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.stats import Scores, bootstrap  # noqa: E402

MODELS = ("pauc", "base", "smart-turn")
NAMES = {"pauc": "Tiny (pauc)", "base": "Base", "smart-turn": "smart-turn"}


def collect(sessions: list[Path]):
    y, cl, p = [], [], {m: [] for m in MODELS}
    for d in sessions:
        events = [json.loads(l) for l in (d / "events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))["labels"]
        probes = {round(e["speech_end_t"], 3): e["models"] for e in events if e["type"] == "probe"}
        turn_starts = sorted(e["t"] for e in events if e["type"] == "speech_start")
        for i, lab in sorted(labels.items(), key=lambda kv: int(kv[0])):
            e = events[int(i)]
            if (lab == "unsure" or e.get("bot_speaking") or e["type"] not in ("hold", "end_of_turn")
                    or e.get("reason") not in ("eot", "", None) or "speech_end_t" not in e):
                continue
            se = round(e["speech_end_t"], 3)
            ps = {k: v["p"] for k, v in probes.get(se, {}).items()}
            if e.get("p") is not None:
                ps[e["rule"].split(":", 1)[1]] = e["p"]
            if not all(m in ps for m in MODELS):
                continue
            y.append((e["type"] == "end_of_turn") == (lab == "right"))
            start = max([t for t in turn_starts if t <= se], default=0.0)
            cl.append(f"{d.name}:{start:.3f}")
            for m in MODELS:
                p[m].append(ps[m])
    y, cl = np.array(y, bool), np.array(cl)
    return {m: Scores(y, np.array(p[m], np.float64), cl, {}, {}) for m in MODELS}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--reps", type=int, default=5000)
    ap.add_argument("--out", default=str(REPO_ROOT / "runs" / "phone" / "compare-labelled.json"))
    args = ap.parse_args()

    models = collect([Path(s) for s in args.sessions])
    y = models["pauc"].labels
    print(f"{y.size} labelled pauses ({int(y.sum())} finished, {int((~y).sum())} not finished), "
          f"{len(set(models['pauc'].cluster))} turns (bootstrap clusters), {args.reps} replicates\n")

    out = {"n": int(y.size), "finished": int(y.sum()), "clusters": len(set(models["pauc"].cluster)), "pairs": {}}
    iv, _ = bootstrap(models, reps=args.reps, metrics=("auc_roc", "fp_at_5_fn"))
    print(f"{'model':<14}{'AUC [95% CI]':>24}{'FP@5%FN [95% CI]':>26}")
    for m in MODELS:
        a, f = iv[m]["auc_roc"], iv[m]["fp_at_5_fn"]
        print(f"{NAMES[m]:<14}{a.value:>8.3f} [{a.lo:.3f}, {a.hi:.3f}]{f.value * 100:>10.1f}% [{f.lo * 100:.1f}, {f.hi * 100:.1f}]")
    out["models"] = {m: {k: vars(iv[m][k]) for k in iv[m]} for m in MODELS}

    print(f"\n{'pair (B - A)':<30}{'dAUC [95% CI]':>26}{'p boot':>9}{'p DeLong':>10}")
    for ref, other in (("base", "pauc"), ("smart-turn", "pauc"), ("smart-turn", "base")):
        _, diffs = bootstrap({ref: models[ref], other: models[other]}, reps=args.reps, metrics=("auc_roc",))
        dd = diffs[other]["auc_roc"]
        sig = "*" if dd.p_boot < 0.05 else ""
        print(f"{NAMES[other] + ' - ' + NAMES[ref]:<30}{dd.diff.value:>+8.3f} [{dd.diff.lo:+.3f}, {dd.diff.hi:+.3f}]"
              f"{dd.p_boot:>9.3f}{dd.p_delong:>10.3f} {sig}")
        out["pairs"][f"{other}-vs-{ref}"] = {"d_auc": dd.diff.value, "lo": dd.diff.lo, "hi": dd.diff.hi,
                                             "p_bootstrap": dd.p_boot, "p_delong": dd.p_delong}
    Path(args.out).write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\n* = p < 0.05 (cluster bootstrap). Saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
