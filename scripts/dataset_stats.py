#!/usr/bin/env python
"""Scan the extracted Easy-Turn shards and report what is actually inside them.

This is a read-only audit. It answers the questions that decide how training
data is built, and produces the dataset table for the thesis:

  * which field carries the turn-taking label (and which fields are dead),
  * language distribution per class,
  * speaker and conversation counts (needed for a leak-free split),
  * total audio duration and per-sample duration percentiles.

Durations are computed from the WAV payload size, which is exact for the
PCM16 mono 16 kHz files in this corpus: (bytes - 44) / 32000.

Usage:
    python scripts/dataset_stats.py
    python scripts/dataset_stats.py --shards 5      # quick sample per class
    python scripts/dataset_stats.py --json data/shards/_stats.json
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import statistics
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SHARD_DIR = REPO_ROOT / "data" / "shards"

BYTES_PER_SECOND = 16000 * 2  # PCM16 mono 16 kHz
WAV_HEADER = 44

# Small text fields worth reading; everything else is skipped by header only.
TEXT_FIELDS = ("txt", "lang", "speaker", "state", "duration", "gender", "extra")

# Sample keys look like  <conversation>_<index>_<start>_<end>  with '.' -> '-',
# e.g. CTS-CN-F2F-2019-11-15-1412_13_55-424_55-880
KEY_RE = re.compile(r"^(?P<conv>.+?)_\d+_[\d-]+_[\d-]+$")
TAG_RE = re.compile(r"<[A-Z]+>")


def human_hours(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h"


def conversation_of(key: str) -> str:
    m = KEY_RE.match(key)
    return m.group("conv") if m else key


def scan_class(name: str, tars: list[Path]) -> dict:
    lang = collections.Counter()
    tags = collections.Counter()
    gender = collections.Counter()
    dataset = collections.Counter()
    field_values: dict[str, collections.Counter] = {
        f: collections.Counter() for f in ("state", "duration")
    }
    speakers: set[str] = set()
    conversations: set[str] = set()
    durations: list[float] = []
    unparsed_keys = 0
    samples = 0

    for t in tars:
        with tarfile.open(t, "r:") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                key, _, ext = m.name.rpartition(".")
                if ext == "wav":
                    samples += 1
                    durations.append(max(0.0, (m.size - WAV_HEADER) / BYTES_PER_SECOND))
                    conv = conversation_of(key)
                    if conv == key:
                        unparsed_keys += 1
                    conversations.add(conv)
                    continue
                if ext not in TEXT_FIELDS:
                    continue
                raw = tf.extractfile(m)
                if raw is None:
                    continue
                value = raw.read().decode("utf-8", "replace").strip()
                if ext == "lang":
                    lang[value] += 1
                elif ext == "speaker":
                    speakers.add(value)
                elif ext == "gender":
                    gender[value] += 1
                elif ext == "txt":
                    found = TAG_RE.findall(value)
                    tags[found[-1] if found else "<NONE>"] += 1
                elif ext == "extra":
                    try:
                        dataset[json.loads(value).get("dataset", "?")] += 1
                    except json.JSONDecodeError:
                        dataset["?"] += 1
                elif ext in field_values:
                    field_values[ext][value] += 1

    durations.sort()

    def pct(p: float) -> float:
        if not durations:
            return 0.0
        return durations[min(len(durations) - 1, int(p * len(durations)))]

    return {
        "shards": len(tars),
        "samples": samples,
        "languages": dict(lang),
        "label_tags": dict(tags),
        "gender": dict(gender),
        "source_datasets": dict(dataset),
        "constant_fields": {
            f: dict(c) for f, c in field_values.items() if len(c) <= 3
        },
        "speakers": len(speakers),
        "conversations": len(conversations),
        "keys_without_conversation_id": unparsed_keys,
        "audio_seconds": round(sum(durations), 1),
        "audio_hours": round(sum(durations) / 3600, 2),
        "duration_s": {
            "min": round(durations[0], 3) if durations else 0,
            "p50": round(pct(0.50), 3),
            "p95": round(pct(0.95), 3),
            "max": round(durations[-1], 3) if durations else 0,
            "mean": round(statistics.fmean(durations), 3) if durations else 0,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", help="class dirs to scan; default: all")
    parser.add_argument(
        "--shards",
        type=int,
        default=0,
        help="scan only N random shards per class (0 = all)",
    )
    parser.add_argument("--seed", type=int, default=0, help="sampling seed")
    parser.add_argument(
        "--json",
        default=str(SHARD_DIR / "_stats.json"),
        help="where to write the report",
    )
    args = parser.parse_args()

    if not SHARD_DIR.is_dir():
        sys.exit(
            f"No directory {SHARD_DIR}\n  Run first:  python scripts/extract_data.py"
        )

    rng = random.Random(args.seed)
    report: dict[str, dict] = {}

    for sub in sorted(p for p in SHARD_DIR.iterdir() if p.is_dir()):
        if args.names and sub.name not in args.names:
            continue
        tars = sorted(sub.rglob("*.tar"))
        if not tars:
            continue
        if args.shards and args.shards < len(tars):
            tars = sorted(rng.sample(tars, args.shards))
            note = f"{args.shards} of {len(sorted(sub.rglob('*.tar')))} shards"
        else:
            note = "all shards"
        print(f"scanning {sub.name} ({note})...", flush=True)
        report[sub.name] = scan_class(sub.name, tars)

    if not report:
        sys.exit("Nothing to scan.")

    print()
    header = f"{'class':<20}{'samples':>9}{'hours':>8}{'spk':>7}{'conv':>7}  languages"
    print(header)
    print("-" * len(header))
    for name, r in report.items():
        langs = ", ".join(f"{k} {v}" for k, v in sorted(r["languages"].items()))
        print(
            f"{name:<20}{r['samples']:>9,}{r['audio_hours']:>8.1f}"
            f"{r['speakers']:>7}{r['conversations']:>7}  {langs}"
        )

    print("\nlabel tag found in .txt (last tag per sample):")
    for name, r in report.items():
        print(f"  {name:<20} {r['label_tags']}")

    print("\nfields with a constant value (unusable as labels):")
    for name, r in report.items():
        print(f"  {name:<20} {r['constant_fields']}")

    print("\nduration per sample (seconds):")
    for name, r in report.items():
        d = r["duration_s"]
        print(
            f"  {name:<20} min {d['min']:>6.2f}  p50 {d['p50']:>6.2f}"
            f"  p95 {d['p95']:>6.2f}  max {d['max']:>7.2f}  mean {d['mean']:>6.2f}"
        )

    totals = {
        "samples": sum(r["samples"] for r in report.values()),
        "hours": round(sum(r["audio_hours"] for r in report.values()), 2),
        "shards": sum(r["shards"] for r in report.values()),
    }
    print(f"\ntotal: {totals['samples']:,} samples, {totals['hours']} h, {totals['shards']} shards")

    out = Path(args.json)
    out.write_text(
        json.dumps(
            {
                "scanned_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "shards_per_class_scanned": args.shards or "all",
                "totals": totals,
                "classes": report,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
