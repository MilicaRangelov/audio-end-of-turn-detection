#!/usr/bin/env python
"""Download AMI individual headset audio (CC BY 4.0) for the full-corpus-ASR partition.

Only the channels of meetings that are in the partition and have word annotations
are fetched (eot.ami). Files go to data/raw/ami/audio/<meeting>/<meeting>.Headset-<ch>.wav.
Complete files (size equal to the server's Content-Length) are skipped, so the
script can be stopped and restarted. Roughly 115 MB per channel-hour; the whole
partition is ~35-40 GB.

The word annotations must be there first (22 MB):
    data/raw/ami/annotations  <- https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip

Usage:
    python scripts/download_ami.py --splits eval          # ~3 GB, enough to test the cache builder
    python scripts/download_ami.py                         # everything (train, dev, eval)
    python scripts/download_ami.py --list                  # what is missing, no download
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot import ami  # noqa: E402

UA = {"User-Agent": "eot-thesis-downloader/1.0"}


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("Content-Length", 0))


def fetch(url: str, dest: Path, retries: int = 3) -> str:
    size = remote_size(url)
    if dest.exists() and dest.stat().st_size == size:
        return "have"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if tmp.stat().st_size != size:
                raise IOError(f"size {tmp.stat().st_size} != {size}")
            tmp.replace(dest)
            return "ok"
        except Exception as e:  # noqa: BLE001 - retry any network error
            if attempt == retries - 1:
                return f"FAILED {e}"
            time.sleep(5 * (attempt + 1))
    return "FAILED"


def jobs(splits: list[str]) -> list[tuple[str, Path]]:
    words = {p.name.split(".")[0] for p in (ami.ANNOTATIONS / "words").glob("*.words.xml")}
    out = []
    for s in ami.speakers():
        if ami.split_of(s.meeting) in splits and s.meeting in words:
            out.append((ami.URL.format(m=s.meeting, ch=s.channel),
                        ami.AUDIO / s.meeting / f"{s.meeting}.Headset-{s.channel}.wav"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "eval"], choices=["train", "dev", "eval"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if not (ami.ANNOTATIONS / "words").exists():
        sys.exit(f"word annotations missing in {ami.ANNOTATIONS} (see the docstring)")

    todo = jobs(args.splits)
    missing = [(u, d) for u, d in todo if not d.exists()]
    print(f"{len(todo)} headset channels in {args.splits}; {len(missing)} not on disk yet")
    if args.list:
        return 0
    t0, done, failed = time.time(), 0, []
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(fetch, u, d): d for u, d in todo}
        for f in as_completed(futs):
            done += 1
            status = f.result()
            if status.startswith("FAILED"):
                failed.append((futs[f].name, status))
            if done % 20 == 0 or status.startswith("FAILED"):
                print(f"  {done}/{len(todo)}  {futs[f].name}: {status}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"done: {len(todo) - len(failed)}/{len(todo)} files ({(time.time() - t0) / 60:.1f} min)")
    for name, st in failed:
        print(f"  {name}: {st}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
