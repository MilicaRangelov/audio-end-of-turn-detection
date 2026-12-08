#!/usr/bin/env python
"""Download JuzneVesti-SR (Serbian interview show, CC BY-SA 4.0) from CLARIN.SI.

http://hdl.handle.net/11356/1679 - five archive parts (JuzneVesti-SR.tgzaa..ae,
4.8 GB together, one .tar.gz split in pieces) plus the metadata file
JuzneVesti-SR.v1.0.jsonl (13 MB: words, word start times, host/guest spans).

Steps, each restartable:
  1. download the parts into data/raw/juznevesti-sr/parts/ (complete parts, size
     equal to the server's Content-Length, are skipped);
  2. unpack the .wav files from the joined parts into data/raw/juznevesti-sr/audio/
     (10,811 files, 16 kHz mono, ~5 GB);
  3. delete the parts (unless --keep-parts).

Usage:
    python scripts/download_juznevesti.py
    python scripts/download_juznevesti.py --keep-parts
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot import juznevesti as jv  # noqa: E402

BASE = "https://www.clarin.si/repository/xmlui/bitstream/handle/11356/1679/"
PARTS = [f"JuzneVesti-SR.tgz{s}" for s in ("aa", "ab", "ac", "ad", "ae")]
UA = {"User-Agent": "eot-thesis-downloader/1.0"}


def remote_size(url: str) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=60) as r:
        return int(r.headers.get("Content-Length", 0))


def fetch(url: str, dest: Path, retries: int = 3) -> None:
    size = remote_size(url)
    if dest.exists() and dest.stat().st_size == size:
        print(f"  have {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            t0, done = time.time(), 0
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if done % (100 << 20) < (1 << 20):
                        print(f"  {dest.name}: {done >> 20} / {size >> 20} MB ({done / 2**20 / (time.time() - t0):.1f} MB/s)",
                              flush=True)
            if tmp.stat().st_size != size:
                raise IOError(f"size {tmp.stat().st_size} != {size}")
            tmp.replace(dest)
            print(f"  ok   {dest.name}")
            return
        except Exception as e:  # noqa: BLE001 - retry any network error
            print(f"  attempt {attempt + 1} failed: {e}")
            if attempt == retries - 1:
                sys.exit(f"download of {url} failed")
            time.sleep(5 * (attempt + 1))


class Joined:
    """The parts read one after another as one file (for tarfile streaming)."""

    def __init__(self, paths):
        self.paths, self.f = list(paths), None

    def read(self, n=-1):
        while True:
            if self.f is None:
                if not self.paths:
                    return b""
                self.f = open(self.paths.pop(0), "rb")
            data = self.f.read(n)
            if data:
                return data
            self.f.close()
            self.f = None

    def close(self):
        # tarfile stops at the end-of-archive block, before EOF of the last
        # part, so that part is still open here (Windows cannot delete it then)
        if self.f is not None:
            self.f.close()
            self.f = None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep-parts", action="store_true")
    args = ap.parse_args()

    parts_dir = jv.ROOT / "parts"
    print("1/3 metadata + archive parts")
    fetch(BASE + jv.META.name, jv.META)
    for p in PARTS:
        fetch(BASE + p, parts_dir / p)

    print("2/3 unpacking .wav files")
    jv.AUDIO.mkdir(parents=True, exist_ok=True)
    t0, n_new, n_have = time.time(), 0, 0
    joined = Joined(parts_dir / p for p in PARTS)
    with tarfile.open(fileobj=joined, mode="r|gz") as tar:
        for m in tar:
            name = Path(m.name).name
            if not m.isfile() or not name.endswith(".wav") or name != Path(name).name:
                continue
            dest = jv.AUDIO / name
            if dest.exists() and dest.stat().st_size == m.size:
                n_have += 1
                continue
            src = tar.extractfile(m)
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(src.read())
            tmp.replace(dest)
            n_new += 1
            if (n_new + n_have) % 1000 == 0:
                print(f"  {n_new + n_have:,} files ({time.time() - t0:.0f}s)", flush=True)
    joined.close()
    total = len(list(jv.AUDIO.glob("*.wav")))
    print(f"  unpacked {n_new:,} new, {n_have:,} already there; {total:,} wav files in {jv.AUDIO}")
    if total < 10_811:
        print("WARNING: expected 10,811 files - not deleting the parts")
        return 1

    if not args.keep_parts:
        print("3/3 deleting the parts")
        for p in PARTS:
            (parts_dir / p).unlink(missing_ok=True)
        try:
            parts_dir.rmdir()
        except OSError:
            pass
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
