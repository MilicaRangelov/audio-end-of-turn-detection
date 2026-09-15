#!/usr/bin/env python
"""Extract Easy-Turn archives into WebDataset shards.

The outer archives (`trainset/*.tar.gz`) are NOT raw audio, but wrappers around
WebDataset shards. They contain `.tar` files with 1000 samples each, and each
sample has 10 fields (.wav .txt .state .speaker .lang .task .gender .emotion
.duration .extra). Therefore, extract ONLY one level: the inner `.tar` files
remain unchanged because training reads them sequentially.

Primeri:
    python scripts/extract_data.py --dry-run
    python scripts/extract_data.py
    python scripts/extract_data.py complete_real --force
    python scripts/extract_data.py --verify
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "data" / "raw" / "easy-turn-train" / "trainset"
OUT_DIR = REPO_ROOT / "data" / "shards"

# Archive name -> class and label.
# The class map follows the plan: complete -> 1, incomplete -> 0, backchannel -> 0, wait -> 1.
# (label = "whether the assistant may take the turn")
CLASSES = {
    "complete_real": ("complete", 1),
    "incomplete_real": ("incomplete", 0),
    "backchannel_real": ("backchannel", 0),
    "wait": ("wait", 1),
    # Synthetic data is downloaded only if Gate B passes.
    "complete_syn": ("complete", 1),
    "incomplete_syn": ("incomplete", 0),
    "backchannel_syn": ("backchannel", 0),
}


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:,.1f} {unit}"
        n /= 1024.0
    return f"{n:,.1f} PB"


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def find_archives(names: list[str]) -> list[Path]:
    if not SRC_DIR.is_dir():
        sys.exit(
            f"Source folder not found: {SRC_DIR}\n"
            "  First run:  python scripts/download_data.py easy-turn-train"
        )
    archives = sorted(SRC_DIR.glob("*.tar.gz"))
    if names:
        wanted = set(names)
        archives = [a for a in archives if a.name.removesuffix(".tar.gz") in wanted]
        missing = wanted - {a.name.removesuffix(".tar.gz") for a in archives}
        if missing:
            sys.exit(f"Archive not found: {', '.join(sorted(missing))}")
    return archives


def extract_one(archive: Path, args: argparse.Namespace) -> dict | None:
    stem = archive.name.removesuffix(".tar.gz")
    cls, label = CLASSES.get(stem, (stem, None))
    dest = OUT_DIR / stem

    print(f"\n=== {stem}  (class '{cls}', label {label}) ===")
    print(f"  archive  : {archive.name}  ({human(archive.stat().st_size)})")
    print(f"  target   : {dest}")

    done_marker = dest / "_extracted.json"
    if done_marker.exists() and not args.force:
        prev = json.loads(done_marker.read_text(encoding="utf-8"))
        print(f"  already extracted - {prev['shards']} shards, skipping (--force to redo)")
        return prev

    if args.dry_run:
        with tarfile.open(archive, "r:gz") as tf:
            members = []
            for m in tf:
                members.append(m)
                if len(members) >= 400:
                    break
        shards = [m for m in members if m.name.endswith(".tar")]
        print(f"  plan     : {len(shards)} shards (from the first {len(members)} members)")
        for m in shards[:3]:
            print(f"      + {m.name}  ({human(m.size)})")
        return None

    if dest.exists() and args.force:
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    start = time.time()
    shards, other, extracted_bytes = 0, 0, 0
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf:
            if member.isdir():
                continue
            tf.extract(member, dest, filter="data")
            extracted_bytes += member.size
            if member.name.endswith(".tar"):
                shards += 1
                if shards % 10 == 0:
                    print(f"      {shards} shards, {human(extracted_bytes)}...")
            else:
                other += 1

    elapsed = time.time() - start
    info = {
        "archive": archive.name,
        "class": cls,
        "label": label,
        "shards": shards,
        "other_files": other,
        "bytes": extracted_bytes,
        "bytes_human": human(extracted_bytes),
        "extracted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    done_marker.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"  complete : {shards} shards, {human(extracted_bytes)} in {elapsed / 60:.1f} min")
    return info


def verify(stems: list[str]) -> int:
    """Open every inner .tar and count samples. Reads the entire dataset from disk."""
    print("\nChecking inner shards (reads the entire dataset and may take a while)...\n")
    bad = 0
    for sub in sorted(OUT_DIR.iterdir()):
        if not sub.is_dir() or (stems and sub.name not in stems):
            continue
        tars = sorted(sub.rglob("*.tar"))
        samples, duration = 0, 0.0
        for t in tars:
            try:
                with tarfile.open(t, "r:") as tf:
                    names = tf.getnames()
                wavs = [n for n in names if n.endswith(".wav")]
                samples += len(wavs)
                if len(names) != len(wavs) * 10:
                    print(f"  WARNING {t.name}: {len(names)} members for {len(wavs)} samples")
            except tarfile.TarError as exc:
                print(f"  CORRUPTED {t}: {exc}")
                bad += 1
        print(f"  {sub.name:<20} {len(tars):>4} shards  {samples:>7} samples")
    print(f"\ncorrupted shards: {bad}")
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help=f"archives ({', '.join(CLASSES)}); default: all downloaded archives")
    parser.add_argument("--dry-run", action="store_true", help="only print what would be extracted")
    parser.add_argument("--force", action="store_true", help="extract again even if already present")
    parser.add_argument("--verify", action="store_true", help="open every shard and count samples")
    args = parser.parse_args()

    if args.verify:
        return verify(args.names)

    archives = find_archives(args.names)
    if not archives:
        sys.exit(f"No *.tar.gz archives found in {SRC_DIR}")

    total_gz = sum(a.stat().st_size for a in archives)
    print(f"Archives: {len(archives)}, total {human(total_gz)}")
    free = shutil.disk_usage(REPO_ROOT).free
    print(f"Free disk space: {human(free)}")
    if not args.dry_run and total_gz * 1.1 > free:
        sys.exit("ABORTED - not enough disk space.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = [r for a in archives if (r := extract_one(a, args))]

    if args.dry_run or not results:
        return 0

    index = {
        "source": "ASLP-lab/Easy-Turn-Trainset",
        "layout": "data/shards/<archive>/<corpus>/<class>_NNNNNNNNN.tar (WebDataset)",
        "sample_fields": [
            "wav", "txt", "state", "speaker", "lang",
            "task", "gender", "emotion", "duration", "extra",
        ],
        "audio_format": "PCM16 mono 16 kHz",
        "class_map": {k: {"class": v[0], "label": v[1]} for k, v in CLASSES.items()},
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "archives": results,
        "total_shards": sum(r["shards"] for r in results),
        "total_bytes": sum(r["bytes"] for r in results),
    }
    index["total_bytes_human"] = human(index["total_bytes"])
    (OUT_DIR / "_index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print(f"total shards     : {index['total_shards']}")
    print(f"total on disk    : {index['total_bytes_human']}")
    print(f"index            : {OUT_DIR / '_index.json'}")
    print("\nIntegrity check:  python scripts/extract_data.py --verify")
    return 0


if __name__ == "__main__":
    sys.exit(main())
