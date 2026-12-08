#!/usr/bin/env python
"""Build a mel cache from JuzneVesti-SR (Serbian interviews, CC BY-SA 4.0).

Windows and labels come from eot.juznevesti: Silero VAD finds every point where
speech stops (the runtime's rules), the host/guest spans say whether the other
speaker comes next (end) or the same speaker continues (pause). No model was
trained on Serbian, so every episode can be used for evaluation; the cluster
for confidence intervals is the episode.

Step 1 (VAD) is the slow one: ~50 h of audio. It is cached in
data/raw/juznevesti-sr/vad.json and can be stopped and restarted.

Usage:
    python scripts/build_cache_juznevesti.py --name juznevesti
    python scripts/build_cache_juznevesti.py --name juznevesti --vad-only     # only step 1
    python scripts/build_cache_juznevesti.py --name juznevesti-test --split test
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot import juznevesti as jv  # noqa: E402
from eot.audio import fit_window  # noqa: E402
from eot.cache import INDEX_SCHEMA, create_mel  # noqa: E402
from eot.config import DECISION_DELAY_S, SAMPLE_RATE  # noqa: E402

CACHE = REPO_ROOT / "data" / "cache"
_VAD = None


def _vad_worker(item):
    """(run key, segment file names) -> (run key, speech segments). One VAD model per process."""
    global _VAD
    import torch
    torch.set_num_threads(1)
    if _VAD is None:
        from eot.runtime import SileroVad
        _VAD = SileroVad()
    key, files = item
    run = jv.Run(key, 0, [jv.Segment(f, "", 0, 0, [], [], "") for f in files], [])
    audio = jv.run_audio(run)
    return key, [[round(a, 4), round(b, 4)] for a, b in jv.speech_segments(audio, _VAD)]


def run_vad(runs, workers: int) -> dict:
    cache = jv.load_vad_cache()
    todo = [(r.key, [s.path for s in r.segments]) for r in runs if r.key not in cache]
    if not todo:
        return cache
    hours = sum(s.end - s.start for r in runs if r.key not in cache for s in r.segments) / 3600
    print(f"VAD: {len(todo):,} runs to do ({hours:.1f} h of audio), {len(cache):,} cached; {workers} workers", flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_vad_worker, it) for it in todo]
        for f in as_completed(futs):
            key, segs = f.result()
            cache[key] = segs
            done += 1
            if done % 100 == 0 or done == len(todo):
                jv.save_vad_cache(cache)
                el = time.time() - t0
                print(f"  {done:,}/{len(todo):,} runs  {el / 60:.1f} min, about {el / done * (len(todo) - done) / 60:.0f} min left",
                      flush=True)
    jv.save_vad_cache(cache)
    return cache


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="juznevesti")
    ap.add_argument("--split", choices=["train", "dev", "test", "all"], default="all",
                    help="the corpus' own ASR split; all of it is unseen by our models (default: all)")
    ap.add_argument("--per-class", type=int, default=0, help="cap per class (0 = keep everything)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--vad-only", action="store_true")
    ap.add_argument("--only-complete", action="store_true",
                    help="testing: use only runs whose audio is all on disk instead of stopping")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    root = CACHE / args.name
    if (root / "meta.json").exists() and not args.force and not args.vad_only:
        sys.exit(f"{root} exists - use --force to rebuild")
    if not jv.META.exists() or not jv.AUDIO.exists():
        sys.exit("JuzneVesti-SR not downloaded - run scripts/download_juznevesti.py")

    t0 = time.time()
    segments = jv.load_segments()
    missing = [s.path for s in segments if not jv.audio_path(s).exists()]
    if missing and not args.only_complete:
        sys.exit(f"{len(missing)} audio files missing, e.g. {missing[:3]} - rerun the download")
    runs = jv.build_runs(segments)
    if missing:
        runs = [r for r in runs if all(jv.audio_path(s).exists() for s in r.segments)]
        print(f"--only-complete: {len(missing):,} files missing, {len(runs):,} complete runs kept")
    print(f"{len(segments):,} segments, {len({s.episode for s in segments})} episodes -> {len(runs):,} runs "
          f"({time.time() - t0:.0f}s)")
    vad = run_vad(runs, args.workers)
    if args.vad_only:
        return 0

    windows, skipped = [], collections.Counter()
    for r in runs:
        ws, sk = jv.derive(r, [tuple(x) for x in vad[r.key]])
        windows += [w for w in ws if args.split == "all" or w.split == args.split]
        skipped += sk
    rng = random.Random(args.seed)
    rng.shuffle(windows)
    if args.per_class:
        keep, n = [], collections.Counter()
        for w in windows:
            if n[w.label] < args.per_class:
                keep.append(w); n[w.label] += 1
        windows = keep
    counts = collections.Counter(w.kind for w in windows)
    roles = collections.Counter(f"{w.kind}-{w.role}" for w in windows)
    print(f"{args.split}: {len(windows):,} windows {dict(counts)} {dict(roles)} from "
          f"{len({w.episode for w in windows})} episodes; skipped {dict(skipped)}")
    if not windows:
        sys.exit("no windows")

    from eot.features import log_mel  # torch/cuda only now

    run_by_key = {r.key: r for r in runs}
    order = sorted(range(len(windows)), key=lambda i: windows[i].run)
    mel = create_mel(root, len(windows))
    rows: list[dict | None] = [None] * len(windows)
    pending, pending_audio = [], []
    cur_key, audio = None, None

    def flush():
        if pending:
            feats = log_mel(np.stack(pending_audio), device=args.device).to("cpu").numpy().astype(np.float16)
            for k, f in zip(pending, feats):
                mel[k] = f
            pending.clear(); pending_audio.clear()

    for done, k in enumerate(order, 1):
        w = windows[k]
        if w.run != cur_key:
            audio, cur_key = jv.run_audio(run_by_key[w.run]), w.run
        end = w.speech_end_s + DECISION_DELAY_S
        seg = audio[int(round(w.turn_start_s * SAMPLE_RATE)): int(round(end * SAMPLE_RATE))]
        pending.append(k); pending_audio.append(fit_window(seg, align="right"))
        rows[k] = dict(row=k, language="sr", label=w.label, kind=w.kind, utterance=w.episode,
                       source_file=w.run, source_row=0, end_s=float(end), speech_end_s=float(w.speech_end_s),
                       pause_s=float(w.pause_s))
        if len(pending) >= args.batch:
            flush()
        if done % 2000 == 0:
            print(f"  {done:,}/{len(windows):,}", flush=True)
    flush()
    mel.flush()

    pq.write_table(pa.Table.from_pylist(rows, schema=INDEX_SCHEMA), root / "index.parquet")
    with (root / "windows.jsonl").open("w", encoding="utf-8") as f:   # row k = windows[k], for the spot check
        for w in windows:
            f.write(json.dumps(jv.window_dict(w), ensure_ascii=False) + "\n")
    meta = {"name": args.name, "source": "JuzneVesti-SR v1.0, http://hdl.handle.net/11356/1679 (CC BY-SA 4.0)",
            "split": args.split, "per_class": args.per_class, "delay_s": DECISION_DELAY_S, "seed": args.seed,
            "rows": len(windows), "episodes": len({w.episode for w in windows}), "shape": list(mel.shape),
            "dtype": "float16", "counts": dict(counts), "roles": dict(roles), "skipped": dict(skipped),
            "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
