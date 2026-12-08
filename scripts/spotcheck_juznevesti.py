#!/usr/bin/env python
"""Check the automatic JuzneVesti-SR labels by ear (blind).

The labels come from host/guest spans: "the other speaker talks next" = end of
turn. That is not always true (an interruption is not a finished turn), so a
random sample is judged by a person who does not see the label. The agreement
is reported next to the results.

make:  N random ends + N random pauses (cache windows.jsonl), each written as a
       clip: up to 10 s of the current turn, a short beep 0.2 s after the speech
       stops (the moment the model decides), then 2.5 s of what follows.
       Clips are numbered in random order; the labels go to key.json only.
check: reads the filled sheet and reports agreement per class.

Answer per clip in the "answer" column:
    1  the speaker had FINISHED the turn at the beep
    0  the speaker was NOT finished (continues, or is interrupted mid-thought)
    ?  cannot tell

Usage:
    python scripts/spotcheck_juznevesti.py make --per-class 25
    python scripts/spotcheck_juznevesti.py check
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot import juznevesti as jv  # noqa: E402
from eot.config import DECISION_DELAY_S, SAMPLE_RATE  # noqa: E402

OUT = REPO_ROOT / "runs" / "juznevesti-spotcheck"
SHEET = OUT / "sheet.csv"
KEY = OUT / "key.json"


def beep(n_s=0.12, hz=1000.0, amp=0.25):
    t = np.arange(int(n_s * SAMPLE_RATE)) / SAMPLE_RATE
    env = np.minimum(1, np.minimum(t, n_s - t) / 0.01)
    return (amp * env * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def make(args) -> int:
    cache = REPO_ROOT / "data" / "cache" / args.cache
    rows = [json.loads(line) for line in (cache / "windows.jsonl").open(encoding="utf-8")]
    if SHEET.exists() and not args.force:
        sys.exit(f"{SHEET} exists - it may hold your answers; use --force to overwrite")
    rng = random.Random(args.seed)
    pick = []
    for label in (1, 0):
        pool = [r for r in rows if r["label"] == label]
        pick += rng.sample(pool, min(args.per_class, len(pool)))
    rng.shuffle(pick)

    runs = {r.key: r for r in jv.build_runs(jv.load_segments()) if r.key in {p["run"] for p in pick}}
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    key, b = [], beep()
    for i, p in enumerate(pick, 1):
        audio = jv.run_audio(runs[p["run"]])
        a = int(max(p["turn_start_s"], p["speech_end_s"] - 10.0) * SAMPLE_RATE)
        z = int(min(len(audio) / SAMPLE_RATE, p["next_speech_s"] + 2.5) * SAMPLE_RATE)
        clip = audio[a:z].copy()
        at = int((p["speech_end_s"] + DECISION_DELAY_S) * SAMPLE_RATE) - a
        clip[at:at + len(b)] += b[: max(0, min(len(b), len(clip) - at))]
        name = f"{i:03d}.wav"
        sf.write(OUT / "clips" / name, np.clip(clip, -1, 1), SAMPLE_RATE)
        key.append({"clip": name, "label": p["label"], "role": p["role"], "episode": p["episode"],
                    "pause_s": p["pause_s"]})
    KEY.write_text(json.dumps(key, indent=1), encoding="utf-8")
    with SHEET.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["clip", "answer", "note"])
        for k in key:
            w.writerow([k["clip"], "", ""])
    print(f"{len(key)} clips in {OUT / 'clips'}; fill the 'answer' column of {SHEET} (1 / 0 / ?)")
    return 0


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def check(args) -> int:
    key = {k["clip"]: k for k in json.loads(KEY.read_text(encoding="utf-8"))}
    with SHEET.open(encoding="utf-8-sig") as f:
        text = f.read()
    delim = ";" if text.count(";") >= text.count(",") else ","
    answers = {r["clip"]: (r.get("answer") or "").strip() for r in csv.DictReader(text.splitlines(), delimiter=delim)}
    res = {}
    for label, name in ((1, "end (other speaker next)"), (0, "pause (same speaker continues)")):
        a = [answers.get(c, "") for c, k in key.items() if k["label"] == label]
        judged = [x for x in a if x in ("0", "1")]
        agree = sum(x == str(label) for x in judged)
        lo, hi = wilson(agree, len(judged))
        res[name] = {"clips": len(a), "judged": len(judged), "unclear": sum(x == "?" for x in a),
                     "empty": sum(x == "" for x in a), "agree": agree,
                     "agreement": agree / len(judged) if judged else None, "ci95": [lo, hi]}
        print(f"{name:<32} judged {len(judged):>3} / {len(a):<3} agree {agree:>3} "
              f"= {100 * agree / max(1, len(judged)):.0f} %  [95% CI {100 * lo:.0f}-{100 * hi:.0f} %]"
              f"   unclear {res[name]['unclear']}, empty {res[name]['empty']}")
    (OUT / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"-> {OUT / 'result.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--cache", default="juznevesti")
    m.add_argument("--per-class", type=int, default=25)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--force", action="store_true")
    sub.add_parser("check")
    args = ap.parse_args()
    return make(args) if args.cmd == "make" else check(args)


if __name__ == "__main__":
    sys.exit(main())
