#!/usr/bin/env python
"""Build a mel cache from AMI (real English meetings, CC BY 4.0).

Windows and labels come from eot.ami (manual word alignment): an end of turn is
a speaker stopping before another speaker takes a real turn, a pause is the
same speaker resuming with nobody else speaking. The window is the current turn
on the speaker's own headset channel, ending DECISION_DELAY_S after the last
word, zero-padded in front - the same view as the other caches and the runtime.
The silence at the end is real recorded silence for both classes, so the tail
cannot become a label cue (see scripts/tail_shortcut.py).

The audio must be downloaded first (scripts/download_ami.py).

Usage:
    python scripts/build_cache_ami.py --split eval --name ami-eval
    python scripts/build_cache_ami.py --split dev --name ami-dev
    python scripts/build_cache_ami.py --split train --name ami-train
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot import ami  # noqa: E402
from eot.audio import fit_window, resample  # noqa: E402
from eot.cache import INDEX_SCHEMA, create_mel  # noqa: E402
from eot.config import DECISION_DELAY_S, SAMPLE_RATE  # noqa: E402
from eot.features import log_mel  # noqa: E402

CACHE = REPO_ROOT / "data" / "cache"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["train", "dev", "eval"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--per-class", type=int, default=0, help="cap per class (0 = keep everything)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--delay-max", type=float, default=None,
                    help="if set, each window ends a delay drawn uniformly from [DECISION_DELAY_S, --delay-max] "
                         "after speech end; windows whose silence is shorter than their delay are dropped "
                         "(speech resumes / someone else speaks before that check)")
    args = ap.parse_args()

    root = CACHE / args.name
    if (root / "meta.json").exists() and not args.force:
        sys.exit(f"{root} exists - use --force to rebuild")

    t0 = time.time()
    by_meeting = collections.defaultdict(list)
    for s in ami.speakers():
        if ami.split_of(s.meeting) == args.split:
            by_meeting[s.meeting].append(s)
    windows, skipped, missing = [], collections.Counter(), []
    for m, ss in sorted(by_meeting.items()):
        if not (ami.ANNOTATIONS / "words" / f"{m}.{ss[0].agent}.words.xml").exists():
            continue
        absent = [s for s in ss if not (ami.AUDIO / m / f"{m}.Headset-{s.channel}.wav").exists()]
        if absent:
            missing += [f"{m}.Headset-{s.channel}" for s in absent]
            continue
        ws, sk = ami.derive(m, [s.agent for s in ss])
        windows += ws
        skipped += sk
    if missing:
        print(f"WARNING: {len(missing)} audio files missing, their meetings are left out "
              f"(run scripts/download_ami.py --splits {args.split}): {missing[:5]}...")
    if not windows:
        sys.exit("no windows - is the audio downloaded?")

    rng = random.Random(args.seed)
    rng.shuffle(windows)
    if args.per_class:
        keep, n = [], collections.Counter()
        for w in windows:
            if n[w.label] < args.per_class:
                keep.append(w); n[w.label] += 1
        windows = keep
    delays = None
    if args.delay_max is not None:
        drng = random.Random(args.seed + 1)
        drawn = [drng.uniform(DECISION_DELAY_S, args.delay_max) for _ in windows]
        kept = [(w, d) for w, d in zip(windows, drawn) if w.pause_s >= d]
        print(f"random delay {DECISION_DELAY_S:g}-{args.delay_max:g} s: {len(kept):,} of {len(windows):,} windows "
              f"have that much silence")
        windows, delays = [w for w, _ in kept], [d for _, d in kept]
    counts = collections.Counter(w.kind for w in windows)
    print(f"{args.split}: {len(windows):,} windows {dict(counts)} from "
          f"{len({(w.meeting, w.agent) for w in windows})} speaker-channels; skipped {dict(skipped)} "
          f"({time.time() - t0:.0f}s)")

    channel = {(s.meeting, s.agent): s.channel for ss in by_meeting.values() for s in ss}
    order = sorted(range(len(windows)), key=lambda i: (windows[i].meeting, windows[i].agent))
    mel = create_mel(root, len(windows))
    rows: list[dict | None] = [None] * len(windows)
    cur_key, audio = None, None
    pending: list[int] = []
    pending_audio: list[np.ndarray] = []

    def flush():
        if pending:
            feats = log_mel(np.stack(pending_audio), device=args.device).to("cpu").numpy().astype(np.float16)
            for k, f in zip(pending, feats):
                mel[k] = f
            pending.clear(); pending_audio.clear()

    done = 0
    for k in order:
        w = windows[k]
        key = (w.meeting, w.agent)
        path = ami.AUDIO / w.meeting / f"{w.meeting}.Headset-{channel[key]}.wav"
        if key != cur_key:
            audio, sr = sf.read(path, dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != SAMPLE_RATE:
                audio = resample(audio, sr, SAMPLE_RATE)
            cur_key = key
        end = w.speech_end_s + (DECISION_DELAY_S if delays is None else delays[k])
        seg = audio[int(round(w.turn_start_s * SAMPLE_RATE)): int(round(end * SAMPLE_RATE))]
        pending.append(k); pending_audio.append(fit_window(seg, align="right"))
        rows[k] = dict(row=k, language="en", label=w.label, kind=w.kind, utterance=f"{w.meeting}.{w.agent}",
                       source_file=str(path.relative_to(REPO_ROOT)), source_row=w.word_index,
                       end_s=float(end), speech_end_s=float(w.speech_end_s), pause_s=float(w.pause_s))
        if len(pending) >= args.batch:
            flush()
        done += 1
        if done % 2000 == 0:
            print(f"  {done:,}/{len(windows):,}  ({done / (time.time() - t0):.0f}/s)", flush=True)
    flush()
    mel.flush()

    pq.write_table(pa.Table.from_pylist(rows, schema=INDEX_SCHEMA), root / "index.parquet")
    meta = {"name": args.name, "source": "AMI full-corpus-ASR partition (CC BY 4.0)", "split": args.split,
            "per_class": args.per_class, "delay_s": DECISION_DELAY_S, "delay_max_s": args.delay_max, "seed": args.seed, "rows": len(windows),
            "shape": list(mel.shape), "dtype": "float16", "counts": dict(counts), "skipped": dict(skipped),
            "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
