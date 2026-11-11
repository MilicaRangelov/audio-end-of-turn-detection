#!/usr/bin/env python
"""Download the material for the room-acoustics tests.

1. OpenSLR 28 "RIRS_NOISES" (1.3 GB zip, Apache 2.0): measured and simulated room
   impulse responses, recorded isotropic room noise, point-source noise.
   -> data/raw/rirs_noises/RIRS_NOISES/  (see eot.acoustics)
2. AMI distant microphone (CC BY 4.0): channel 1 of microphone array 1 for every
   AMI eval meeting that has headset audio, ~35 MB per meeting (~0.5 GB).
   -> data/raw/ami/audio/<meeting>/<meeting>.Array1-01.wav
   Same meetings, same word timings as ami-eval, recorded from the table: a real
   room with real reverberation and noise, no simulation.

Finished files are skipped, so the script can be stopped and restarted.

Usage:
    python scripts/download_acoustics.py              # both
    python scripts/download_acoustics.py --only rirs
    python scripts/download_acoustics.py --only ami
"""

from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from download_ami import fetch  # noqa: E402
from eot import acoustics, ami  # noqa: E402

RIRS_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"
ARRAY_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Array1-01.wav"


def eval_meetings() -> list[str]:
    """AMI eval meetings that have headset audio on disk (the ones in ami-eval)."""
    ms = sorted({s.meeting for s in ami.speakers() if ami.split_of(s.meeting) == "eval"})
    return [m for m in ms if any((ami.AUDIO / m).glob(f"{m}.Headset-*.wav"))]


def rirs() -> int:
    root = acoustics.ROOT.parent
    if acoustics.REAL.exists() and any(acoustics.REAL.glob("*.wav")):
        print(f"have {acoustics.ROOT}")
        return 0
    zpath = root / "rirs_noises.zip"
    t0 = time.time()
    print(f"downloading {RIRS_URL} (1.3 GB) -> {zpath}", flush=True)
    status = fetch(RIRS_URL, zpath)
    print(f"  {status} ({(time.time() - t0) / 60:.1f} min)")
    if status.startswith("FAILED"):
        return 1
    print("unpacking ...", flush=True)
    with zipfile.ZipFile(zpath) as z:
        for member in z.namelist():  # refuse paths that would leave the target folder
            if member.startswith(("/", "\\")) or ".." in Path(member).parts:
                sys.exit(f"unsafe path in zip: {member}")
        z.extractall(root)
    rir_files, noise_files = acoustics.real_files()
    print(f"  {len(rir_files)} measured RIRs, {len(noise_files)} recorded noises in {acoustics.REAL}")
    print(f"  simulated RIR rooms: {sum(1 for _ in acoustics.SIMULATED.rglob('*.wav')):,} files")
    zpath.unlink()
    return 0


def ami_array() -> int:
    meetings = eval_meetings()
    if not meetings:
        sys.exit("no AMI eval headset audio found - ami-eval must be built first")
    print(f"AMI array 1, channel 1 for {len(meetings)} eval meetings: {' '.join(meetings)}")
    failed = 0
    for m in meetings:
        dest = ami.AUDIO / m / f"{m}.Array1-01.wav"
        status = fetch(ARRAY_URL.format(m=m), dest)
        print(f"  {dest.name}: {status}", flush=True)
        failed += status.startswith("FAILED")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["rirs", "ami"], default=None)
    args = ap.parse_args()
    rc = 0
    if args.only in (None, "rirs"):
        rc |= rirs()
    if args.only in (None, "ami"):
        rc |= ami_array()
    return rc


if __name__ == "__main__":
    sys.exit(main())
