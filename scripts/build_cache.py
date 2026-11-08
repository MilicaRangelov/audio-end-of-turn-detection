#!/usr/bin/env python
"""Select windows from the Scicom corpus and write them as a mel cache.

Two phases. The first reads only metadata and decides which windows to keep -
per language, a fixed number of positives and negatives, drawn so that as many
positives as possible come from the same utterances as the negatives. The
second phase decodes just the selected utterances, cuts the windows, computes
log-mel on the GPU and writes them to the memmap.

Usage:
    python scripts/build_cache.py --name train-s --split train --per-class 10000
    python scripts/build_cache.py --name val --split validation --per-class 0   # everything
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.audio import decode  # noqa: E402
from eot.cache import INDEX_SCHEMA, create_mel  # noqa: E402
from eot.config import DECISION_DELAY_S  # noqa: E402
from eot.features import log_mel  # noqa: E402
from eot.windows import Window, cut, derive_windows, timestamp_offset  # noqa: E402

RAW = REPO_ROOT / "data" / "raw"
CACHE = REPO_ROOT / "data" / "cache"


# Scicom file prefix per language code; scicom-eval holds validation + test of all 13.
SCICOM_NAMES = {"en": "english", "fr": "french", "de": "german", "it": "italian", "ja": "japanese",
                "ko": "korean", "zh": "mandarin", "pl": "polish", "pt": "portuguese", "ru": "russian",
                "es": "spanish", "th": "thai", "tr": "turkish"}


def split_files(lang: str, split: str) -> list[Path]:
    base = RAW / f"scicom-{lang}" / "data"
    if split == "train":
        return sorted(base.glob("*.parquet")) + sorted((base / "train").glob("*.parquet"))
    if base.exists():
        return sorted((base / split).glob("*.parquet"))
    # Languages never downloaded for training (unseen-language tests): use scicom-eval.
    files = sorted((RAW / "scicom-eval" / "data" / split).glob(f"ml-{SCICOM_NAMES[lang]}-*.parquet"))
    if not files:
        sys.exit(f"no {split} files for {lang} in scicom-{lang} or scicom-eval")
    return files


# --------------------------------------------------------------------------- phase 1


def select(lang: str, split: str, per_class: int, rng: random.Random, args) -> list[dict]:
    """Pick windows for one language. Returns dicts ready for the index."""
    utterances: list[tuple[str, int, str, list[Window]]] = []  # (file, row, id, windows)
    for path in split_files(lang, split):
        table = pq.read_table(path, columns=["id", "duration", "silence_spans"])
        ids = table.column("id").to_pylist()
        durs = table.column("duration").to_pylist()
        spans = table.column("silence_spans").to_pylist()
        for i, (uid, dur, sp) in enumerate(zip(ids, durs, spans)):
            # Offset needs the decoded length, which we do not have yet; windows
            # are stored in corpus time and shifted at decode time.
            ws = derive_windows(sp or [], dur, 0.0, delay_s=args.delay, min_pause_s=args.min_pause)
            if ws:
                utterances.append((str(path), i, uid, ws))

    if per_class <= 0:  # take everything
        chosen = utterances
        pos_cap = neg_cap = float("inf")
    else:
        with_neg = [u for u in utterances if any(w.label == 0 for w in u[3])]
        without = [u for u in utterances if not any(w.label == 0 for w in u[3])]
        rng.shuffle(with_neg)
        rng.shuffle(without)
        chosen = with_neg + without
        pos_cap = neg_cap = per_class

    rows: list[dict] = []
    n_pos = n_neg = 0
    for path, i, uid, ws in chosen:
        for w in ws:
            if w.label == 1 and n_pos >= pos_cap:
                continue
            if w.label == 0 and n_neg >= neg_cap:
                continue
            delay = args.delay
            if args.delay_max is not None:
                # Randomised tail: the model must not depend on one exact cut point.
                delay = rng.uniform(args.delay, args.delay_max)
                if w.pause_s < delay:
                    continue  # speech resumes before this cut; no decision would happen
            rows.append(dict(language=lang, label=w.label, kind=w.kind, utterance=uid,
                             source_file=path, source_row=i, end_s=w.speech_end_s + delay,
                             speech_end_s=w.speech_end_s, pause_s=w.pause_s))
            n_pos += w.label == 1
            n_neg += w.label == 0
        if n_pos >= pos_cap and n_neg >= neg_cap:
            break
    return rows


# --------------------------------------------------------------------------- phase 2


def materialise(rows: list[dict], mel: np.memmap, args) -> None:
    """Decode selected utterances, cut every window, write features."""
    by_file: dict[str, dict[int, list[int]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, r in enumerate(rows):
        by_file[r["source_file"]][r["source_row"]].append(k)

    device = args.device
    done = 0
    start = time.time()

    def decode_row(item):
        src_row, blob, dur = item
        audio = decode(blob)
        return src_row, audio, timestamp_offset(audio.shape[0], dur)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for path, wanted in by_file.items():
            parquet = pq.ParquetFile(path)
            offset = 0
            for rg in range(parquet.num_row_groups):
                n = parquet.metadata.row_group(rg).num_rows
                local = [(r - offset, r) for r in wanted if offset <= r < offset + n]
                offset += n
                if not local:
                    continue
                table = parquet.read_row_group(rg, columns=["audio", "duration"])
                sub = table.take(pa.array([l for l, _ in local]))
                audios = sub.column("audio").to_pylist()
                durs = sub.column("duration").to_pylist()
                items = [(src, a["bytes"], d) for (_, src), a, d in zip(local, audios, durs)]

                for chunk_start in range(0, len(items), args.batch):
                    chunk = items[chunk_start:chunk_start + args.batch]
                    windows, targets = [], []
                    for src_row, audio, off in pool.map(decode_row, chunk):
                        for k in wanted[src_row]:
                            r = rows[k]
                            w = Window(end_s=r["end_s"] + off, label=r["label"], kind=r["kind"],
                                       speech_end_s=r["speech_end_s"] + off, pause_s=r["pause_s"])
                            windows.append(cut(audio, w))
                            targets.append(k)
                            # record the offset actually used
                            rows[k]["end_s"] = w.end_s
                            rows[k]["speech_end_s"] = w.speech_end_s
                    feats = log_mel(np.stack(windows), device=device).to("cpu").numpy().astype(np.float16)
                    for k, f in zip(targets, feats):
                        mel[k] = f
                    done += len(targets)
            rate = done / max(time.time() - start, 1e-6)
            print(f"  {done:>8,}/{len(rows):,} windows  ({rate:.0f}/s)  {Path(path).name}", flush=True)
    mel.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="cache directory name under data/cache/")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="train")
    parser.add_argument("--languages", nargs="+", default=["en", "pl", "ru", "es", "zh"])
    parser.add_argument("--per-class", type=int, default=10_000,
                        help="positives and negatives per language; 0 = keep everything")
    parser.add_argument("--delay", type=float, default=DECISION_DELAY_S,
                        help="seconds after speech stops that the window ends (lower bound if --delay-max)")
    parser.add_argument("--delay-max", type=float, default=None,
                        help="if set, each window gets a delay drawn uniformly from [--delay, --delay-max]")
    parser.add_argument("--min-pause", type=float, default=DECISION_DELAY_S)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = CACHE / args.name
    if (root / "meta.json").exists() and not args.force:
        sys.exit(f"{root} exists - use --force to rebuild")

    rng = random.Random(args.seed)
    t0 = time.time()
    rows: list[dict] = []
    print(f"phase 1: selecting windows ({args.split}, {args.per_class or 'all'} per class per language)")
    for lang in args.languages:
        picked = select(lang, args.split, args.per_class, rng, args)
        n_pos = sum(r["label"] for r in picked)
        utts = len({r["utterance"] for r in picked})
        print(f"  {lang}: {len(picked):>7,} windows  pos {n_pos:>6,}  neg {len(picked) - n_pos:>6,}  "
              f"from {utts:,} utterances")
        rows.extend(picked)
    rng.shuffle(rows)  # so any prefix of the cache is a fair sample
    print(f"  total {len(rows):,} windows  ({time.time() - t0:.0f}s)\n")

    size_gb = len(rows) * 80 * 800 * 2 / 2**30
    print(f"phase 2: decoding + log-mel -> {root / 'mel.npy'}  ({size_gb:.1f} GB)")
    mel = create_mel(root, len(rows))
    materialise(rows, mel, args)

    for k, r in enumerate(rows):
        r["row"] = k
    table = pa.Table.from_pylist(rows, schema=INDEX_SCHEMA)
    pq.write_table(table, root / "index.parquet")

    counts = collections.Counter((r["language"], r["label"]) for r in rows)
    meta = {
        "name": args.name, "split": args.split, "languages": args.languages,
        "per_class": args.per_class, "delay_s": args.delay, "delay_max_s": args.delay_max,
        "min_pause_s": args.min_pause,
        "seed": args.seed, "rows": len(rows), "shape": list(mel.shape), "dtype": "float16",
        "counts": {f"{l}/{'pos' if y else 'neg'}": n for (l, y), n in sorted(counts.items())},
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
