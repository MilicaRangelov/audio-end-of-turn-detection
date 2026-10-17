#!/usr/bin/env python
"""Calibrate every model in eot.registry that is not calibrated yet.

The staged rule's thresholds (P >= 0.6 at 0.2 s, >= 0.3 at 0.5 s) are in
calibrated probability. Every model needs its own calibration for the same
thresholds to mean the same thing - otherwise a live comparison between
models compares their raw score scales, not their decisions.

Runs scripts/calibrate.py once per model (~1-3 min each on the GPU; logits are
cached, so a re-run is instant). ONNX fp32 shares the PyTorch entry.

Usage:
    python scripts/calibrate_all.py
    python scripts/calibrate_all.py --list
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.registry import MODELS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="only show which models are calibrated")
    args = parser.parse_args()

    for i, e in enumerate(MODELS, 1):
        state = "missing" if not e.available else ("calibrated" if e.calibrated else "NOT calibrated")
        print(f"{i:>2}. {e.label:<45} {state}")
    if args.list:
        return 0

    todo = [e for e in MODELS if e.available and not e.calibrated]
    print(f"\n{len(todo)} to calibrate\n")
    for k, e in enumerate(todo, 1):
        t0 = time.time()
        print(f"=== [{k}/{len(todo)}] {e.label}", flush=True)
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "calibrate.py"), "--model", str(e.file)], check=True)
        print(f"    ({(time.time() - t0) / 60:.1f} min)\n", flush=True)
    print("done" if todo else "nothing to do")
    return 0


if __name__ == "__main__":
    sys.exit(main())
