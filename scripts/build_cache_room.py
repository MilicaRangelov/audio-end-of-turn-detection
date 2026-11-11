#!/usr/bin/env python
"""Training cache with simulated rooms: windows of train-m and et-train2, re-cut from reverberant, noisy audio.

T3 step 2 (PLAN-SIR-i-testovi.md). The robustness test (build_cache_acoustic.py) showed a
significant drop under moderate reverberation on ET clean, so the model is trained with room
acoustics. Windows are drawn at random from the existing training caches (same split, same
labels, same cut points); the source utterance is decoded again, and before the window is cut
it gets, independently,
    reverberation  p = 0.5  a simulated RIR (small / medium / large rooms, image method), and
    noise          p = 0.5  a MUSAN point-source noise convolved with another RIR of the same
                            room (if reverberant), at SNR uniform 5-25 dB,
so about a quarter of the windows stay clean (eot.acoustics.SimulatedRooms). Only simulated
RIRs and point-source noise are used here; the measured RIRs and recorded room noise stay for
the test, so the test rooms are never heard in training.

Usage:
    python scripts/build_cache_room.py --name train-room --scicom 70000 --et 30000
Then train with the extra cache in --mix (COMMANDS.md section 9).
"""

from __future__ import annotations

import argparse
import collections
import json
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
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eot.acoustics import SimulatedRooms  # noqa: E402
from eot.audio import decode, fit_window  # noqa: E402
from eot.cache import INDEX_SCHEMA, create_mel, open_cache  # noqa: E402
from eot.config import DECISION_DELAY_S, SAMPLE_RATE  # noqa: E402
from eot.features import log_mel  # noqa: E402

CACHE = REPO_ROOT / "data" / "cache"
INFO_SCHEMA = pa.schema([("row", pa.int64()), ("room", pa.string()), ("rir", pa.string()),
                         ("noise", pa.string()), ("snr_db", pa.float32())])


def pick(cache: str, n: int, rng: np.random.Generator) -> list[dict]:
    c = open_cache(CACHE / cache)
    rows = c.index.to_pylist()
    idx = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
    return [rows[i] for i in sorted(idx)]


def scicom_audio(rows: list[dict], workers: int):
    """Yield (row dict, audio up to the cut) for Scicom rows, reading each parquet row group once."""
    by_file: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_file[r["source_file"]].append(r)

    def dec(item):
        r, blob = item
        audio = decode(blob)
        return r, audio[: int(round(r["end_s"] * SAMPLE_RATE))]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for path, rs in by_file.items():
            pf = pq.ParquetFile(path)
            want = collections.defaultdict(list)
            for r in rs:
                want[r["source_row"]].append(r)
            offset = 0
            for rg in range(pf.num_row_groups):
                n = pf.metadata.row_group(rg).num_rows
                local = sorted(k for k in want if offset <= k < offset + n)
                if local:
                    table = pf.read_row_group(rg, columns=["audio"]).take(pa.array([k - offset for k in local]))
                    blobs = [a["bytes"] for a in table.column("audio").to_pylist()]
                    items = [(r, b) for k, b in zip(local, blobs) for r in want[k]]
                    yield from pool.map(dec, items)
                offset += n


def et_audio(rows: list[dict], seed: int):
    """Yield (row dict, audio + noise-floor tail) for Easy-Turn rows (as build_cache_easyturn.py)."""
    from build_cache_easyturn import SHARDS, append_tail, read_train

    tars = {p.name: p for p in SHARDS.rglob("*.tar")}
    by_key = {r["utterance"]: r for r in rows}
    wanted = [(r["utterance"], tars[r["source_file"].split("/", 1)[1]]) for r in rows]
    for i, (key, _spk, wav, _shard) in enumerate(read_train(wanted)):
        r = by_key[key]
        audio = decode(wav)
        audio = append_tail(audio, DECISION_DELAY_S, np.random.default_rng([seed, 7, i]))
        yield r, audio


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="train-room")
    ap.add_argument("--scicom", type=int, default=70_000, help="windows drawn from data/cache/train-m")
    ap.add_argument("--et", type=int, default=30_000, help="windows drawn from data/cache/et-train2")
    ap.add_argument("--p-reverb", type=float, default=0.5)
    ap.add_argument("--p-noise", type=float, default=0.5)
    ap.add_argument("--snr", type=float, nargs=2, default=[5.0, 25.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    root = CACHE / args.name
    if (root / "meta.json").exists() and not args.force:
        sys.exit(f"{root} exists - use --force to rebuild")
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    sc_rows, et_rows = pick("train-m", args.scicom, rng), pick("et-train2", args.et, rng)
    n = len(sc_rows) + len(et_rows)
    print(f"{len(sc_rows):,} Scicom + {len(et_rows):,} Easy-Turn windows -> {root}  "
          f"({n * 80 * 800 * 2 / 2**30:.1f} GB)", flush=True)
    rooms = SimulatedRooms()
    print(f"simulated rooms: {len(rooms.rooms)}, point-source noises: {len(rooms.noises)}", flush=True)

    mel = create_mel(root, n)
    out_rows, infos, buf = [], [], []

    def flush():
        if buf:
            feats = log_mel(np.stack([w for _, w in buf]), device=args.device).to("cpu").numpy().astype(np.float16)
            for (k, _), f in zip(buf, feats):
                mel[k] = f
            buf.clear()

    def source():
        yield from scicom_audio(sc_rows, args.workers)
        yield from et_audio(et_rows, args.seed)

    for k, (r, audio) in enumerate(source()):
        aug, info = rooms.augment(audio, np.random.default_rng([args.seed, k]), args.p_reverb, args.p_noise,
                                  tuple(args.snr))
        buf.append((k, fit_window(aug, align="right")))
        out_rows.append({**r, "row": k})
        infos.append({"row": k, **info})
        if len(buf) >= args.batch:
            flush()
        if (k + 1) % 2000 == 0:
            print(f"  {k + 1:>7,}/{n:,}  ({(k + 1) / (time.time() - t0):.0f} windows/s)", flush=True)
    flush()
    mel.flush()
    if len(out_rows) != n:
        sys.exit(f"expected {n} windows, got {len(out_rows)}")

    pq.write_table(pa.Table.from_pylist(out_rows, schema=INDEX_SCHEMA), root / "index.parquet")
    pq.write_table(pa.Table.from_pylist(infos, schema=INFO_SCHEMA), root / "conditions.parquet")
    rev = sum(1 for i in infos if i["rir"])
    noi = sum(1 for i in infos if i["noise"])
    clean = sum(1 for i in infos if not i["rir"] and not i["noise"])
    counts = collections.Counter((r["language"], r["label"]) for r in out_rows)
    meta = {"name": args.name, "sources": {"train-m": len(sc_rows), "et-train2": len(et_rows)},
            "p_reverb": args.p_reverb, "p_noise": args.p_noise, "snr_db": args.snr, "seed": args.seed,
            "rows": n, "shape": list(mel.shape), "dtype": "float16", "delay_s": DECISION_DELAY_S,
            "reverberant": rev, "noisy": noi, "clean": clean,
            "counts": {f"{l}/{'pos' if y else 'neg'}": c for (l, y), c in sorted(counts.items())},
            "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {(time.time() - t0) / 60:.1f} min: {rev:,} reverberant, {noi:,} noisy, {clean:,} clean -> {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
