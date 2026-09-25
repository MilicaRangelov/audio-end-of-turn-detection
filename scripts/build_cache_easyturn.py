#!/usr/bin/env python
"""Build a mel cache from Easy-Turn (real Mandarin telephone conversation).

Easy-Turn clips are already windows: a `complete` clip ends where a turn ended,
an `incomplete` clip where the speaker paused mid-turn, a `backchannel` clip is
a short "mhm". But they are cut tight - median trailing silence is ~20 ms -
whereas our windows end DECISION_DELAY_S after speech stops. To keep one task
definition across corpora, a tail of that length is appended. It is noise at
the clip's own noise floor, not digital silence: both classes get the same
treatment, so it cannot become a label cue, and it does not look like padding.

Binary labels:  complete -> 1,  incomplete -> 0,  backchannel -> 0.
`wait` is not used for training; it is barge-in evaluation material.

Usage:
    python scripts/build_cache_easyturn.py --name et-train --split train --per-class 10000
    python scripts/build_cache_easyturn.py --name et-test --split test
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.audio import decode, fit_window  # noqa: E402
from eot.cache import INDEX_SCHEMA, create_mel  # noqa: E402
from eot.config import DECISION_DELAY_S, HOP_LENGTH, SAMPLE_RATE  # noqa: E402
from eot.features import log_mel  # noqa: E402

SHARDS = REPO_ROOT / "data" / "shards"
TESTSET = REPO_ROOT / "data" / "raw" / "easy-turn-test" / "testset"
CACHE = REPO_ROOT / "data" / "cache"

LABELS = {"complete": 1, "incomplete": 0, "backchannel": 0}
TRAIN_DIRS = {"complete": "complete_real", "incomplete": "incomplete_real", "backchannel": "backchannel_real"}


def noise_floor(audio: np.ndarray) -> float:
    """RMS of the quietest tenth of 10 ms frames - the clip's own background."""
    k = audio.shape[0] // HOP_LENGTH
    if k < 5:
        return 1e-4
    frames = np.sqrt((audio[: k * HOP_LENGTH].reshape(k, HOP_LENGTH) ** 2).mean(axis=1))
    return float(max(np.percentile(frames, 10), 1e-5))


def append_tail(audio: np.ndarray, seconds: float, rng: np.random.Generator) -> np.ndarray:
    n = int(round(seconds * SAMPLE_RATE))
    if n <= 0:
        return audio
    tail = rng.normal(0.0, noise_floor(audio), n).astype(np.float32)
    return np.concatenate([audio, tail])


# --------------------------------------------------------------------------- readers


def list_train(cls: str) -> list[tuple[str, Path]]:
    """(utterance key, shard) for every clip of a class - headers only, no audio read."""
    out = []
    for tar in sorted((SHARDS / TRAIN_DIRS[cls]).rglob("*.tar")):
        with tarfile.open(tar, "r:") as tf:
            out.extend((m.name[:-4], tar) for m in tf if m.name.endswith(".wav"))
    return out


def read_train(wanted: list[tuple[str, Path]]):
    """Yield (key, speaker, wav_bytes, shard_name) for the chosen clips, shard by shard."""
    by_tar: dict[Path, set[str]] = collections.defaultdict(set)
    for key, tar in wanted:
        by_tar[tar].add(key)
    for tar, keys in by_tar.items():
        pending: dict[str, dict] = {}
        with tarfile.open(tar, "r:") as tf:
            for m in tf:
                key, _, ext = m.name.rpartition(".")
                if key not in keys or ext not in ("wav", "speaker"):
                    continue
                slot = pending.setdefault(key, {})
                slot[ext] = tf.extractfile(m).read()
                if "wav" in slot and "speaker" in slot:
                    yield key, slot["speaker"].decode().strip(), slot["wav"], tar.name
                    del pending[key]


def iter_test(cls: str):
    """Yield (utterance_id, speaker, wav_bytes) from the test-set JSONL lists."""
    lists = list((TESTSET / cls).glob("*.list"))
    for lst in lists:
        for line in lst.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            wav = (TESTSET / row["wav"].lstrip("./")).resolve()
            yield row["key"], row.get("speaker", ""), wav.read_bytes(), lst.name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", choices=["train", "test"], default="train",
                        help="which Easy-Turn release to read: the training shards, or the "
                             "published test set")
    parser.add_argument("--use-split", choices=["train", "val", "test"], default=None,
                        help="keep only clips assigned to this split by "
                             "data/easyturn_splits.json (from scripts/split_easyturn.py). "
                             "Required for any honest evaluation of a model trained on "
                             "Easy-Turn: without it, splits share conversations and speakers.")
    parser.add_argument("--split-manifest", default=str(REPO_ROOT / "data" / "easyturn_splits.json"))
    parser.add_argument("--classes", nargs="+", default=list(LABELS))
    parser.add_argument("--per-class", type=int, default=0, help="clips per class; 0 = all")
    parser.add_argument("--tail", type=float, default=DECISION_DELAY_S, help="seconds of noise-floor tail to append")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = CACHE / args.name
    if (root / "meta.json").exists() and not args.force:
        sys.exit(f"{root} exists - use --force to rebuild")

    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    t0 = time.time()

    # phase 1: choose clips, then read only those.
    selected: list[tuple[str, str, bytes, str, str]] = []
    print(f"phase 1: reading {args.split} clips")
    assignment: dict[str, str] | None = None
    if args.use_split:
        manifest_path = Path(args.split_manifest)
        if not manifest_path.exists():
            sys.exit(f"{manifest_path} not found - run scripts/split_easyturn.py first")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assignment = manifest["splits"]
        print(f"  using split '{args.use_split}' from {manifest_path.name} "
              f"({len(assignment):,} keys, unit: {manifest['unit']})")

    for cls in args.classes:
        if args.split == "train":
            keys = list_train(cls)
            if assignment is not None:
                before = len(keys)
                keys = [(k, t) for k, t in keys if assignment.get(k) == args.use_split]
                print(f"  {cls:<12} {before:,} -> {len(keys):,} clips after split filter")
            if args.per_class and len(keys) > args.per_class:
                keys = rng.sample(keys, args.per_class)
            items = [(uid, spk, wav, src, cls) for uid, spk, wav, src in read_train(keys)]
        else:
            items = [(uid, spk, wav, src, cls) for uid, spk, wav, src in iter_test(cls)]
            if args.per_class and len(items) > args.per_class:
                items = rng.sample(items, args.per_class)
        print(f"  {cls:<12} {len(items):>7,} clips  (label {LABELS[cls]})")
        selected.extend(items)
    rng.shuffle(selected)
    print(f"  total {len(selected):,} windows  ({time.time() - t0:.0f}s)\n")

    # phase 2
    print(f"phase 2: tail {args.tail:.2f}s + log-mel -> {root / 'mel.npy'}  ({len(selected) * 128000 / 2**30:.1f} GB)")
    mel = create_mel(root, len(selected))
    rows: list[dict] = []
    for start in range(0, len(selected), args.batch):
        chunk = selected[start : start + args.batch]
        windows = []
        for uid, spk, wav, src, cls in chunk:
            audio = decode(wav)  # mono float32 at SAMPLE_RATE; synthetic test clips are 24 kHz
            speech_end = audio.shape[0] / SAMPLE_RATE
            audio = append_tail(audio, args.tail, nrng)
            windows.append(fit_window(audio, align="right"))
            rows.append(dict(language="zh", label=LABELS[cls], kind=cls, utterance=uid,
                             source_file=f"easy-turn/{src}", source_row=-1,
                             end_s=speech_end + args.tail, speech_end_s=speech_end, pause_s=float("nan")))
        feats = log_mel(np.stack(windows), device=args.device).to("cpu").numpy().astype(np.float16)
        mel[start : start + len(chunk)] = feats
        if (start // args.batch) % 50 == 0:
            print(f"  {start + len(chunk):>8,}/{len(selected):,}", flush=True)
    mel.flush()

    for k, r in enumerate(rows):
        r["row"] = k
    pq.write_table(pa.Table.from_pylist(rows, schema=INDEX_SCHEMA), root / "index.parquet")
    counts = collections.Counter((r["kind"], r["label"]) for r in rows)
    meta = {
        "name": args.name, "source": "ASLP-lab/Easy-Turn", "split": args.split, "classes": args.classes,
        "per_class": args.per_class, "tail_s": args.tail, "seed": args.seed, "rows": len(rows),
        "use_split": args.use_split, "split_manifest": args.split_manifest if args.use_split else None,
        "shape": list(mel.shape), "dtype": "float16",
        "counts": {f"{c}/label{y}": n for (c, y), n in sorted(counts.items())},
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
