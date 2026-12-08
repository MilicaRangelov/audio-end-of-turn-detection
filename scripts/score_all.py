#!/usr/bin/env python
"""Score every model on every test set once and keep the per-window probabilities.

Confidence intervals and paired tests (scripts/compare_scores.py) need the
probability of every window, not only the summary numbers, so each model/set
pair is scored once into runs/scores/<model>/<set>.npz. Existing files are
skipped, so the script can be stopped and restarted.

Sets:
    scicom-val       data/cache/val            in-domain validation (used for selection)
    scicom-test13    data/cache/scicom-test13  Scicom test, all 13 languages (8 never trained on)
    et-official      data/cache/et-test        Easy-Turn official test (700 real)
    et-clean         data/cache/et-test2       Easy-Turn speaker-disjoint held-out
    et-clean-gate20  et-clean with a simulated 20 dB noise-suppression gate (.pt only)
    krisp-0.2        Krisp at 0.2 s, clustered by speaker (.pt only)
    smart-turn       smart-turn-v3.2 test, 23 languages (needs data/raw/smart-turn-test)
    ami-eval         AMI eval meetings: real English conversation, 12 speakers (scripts/build_cache_ami.py)
    juznevesti       JuzneVesti-SR: Serbian interviews, host/guest turns, never trained on (scripts/build_cache_juznevesti.py)
    rob-<src>-<cond> room-acoustics test caches (scripts/build_cache_acoustic.py), clustered by speaker;
                     --sets rob picks every rob-* cache that exists

Usage:
    python scripts/score_all.py                                  # default models, all sets
    python scripts/score_all.py --models current gate-aug --sets scicom-test13
    python scripts/score_all.py --list                           # what exists / what is missing
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.registry import find  # noqa: E402

SCRIPTS = REPO_ROOT / "scripts"
CACHE = REPO_ROOT / "data" / "cache"
OUT = REPO_ROOT / "runs" / "scores"
SMART_TURN_DATA = REPO_ROOT / "data" / "raw" / "smart-turn-test" / "data"

DEFAULT_MODELS = ["current", "seed0", "seed2", "gate-aug", "current-int8", "gate-aug-int8", "smart-turn"]
CACHE_SETS = {"scicom-val": "val", "scicom-test13": "scicom-test13", "et-official": "et-test", "et-clean": "et-test2",
              "ami-eval": "ami-eval", "ami-eval-dj": "ami-eval-dj", "et-clean-dj": "et-test2-dj",
              "juznevesti": "juznevesti"}
ALL_SETS = [*CACHE_SETS, "et-clean-gate20", "krisp-0.2", "krisp-r0.5", "krisp-r0.8", "smart-turn"]


def command(model_path: Path, is_onnx: bool, name: str, out: Path) -> list[str] | str:
    """The evaluation command, or a string saying why this pair is skipped."""
    py = sys.executable
    model_args = ["--onnx" if is_onnx else "--checkpoint", str(model_path)]
    if name in CACHE_SETS or name.startswith("rob-"):
        cache = CACHE / CACHE_SETS.get(name, name)
        if not (cache / "meta.json").exists():
            return f"cache {cache.name} not built"
        return [py, str(SCRIPTS / "eval_cache.py"), "--cache", str(cache), *model_args, "--save-scores", str(out)]
    if name == "et-clean-gate20":
        if is_onnx:
            return "noise gate is applied to .pt models only"
        return [py, str(SCRIPTS / "eval_cache.py"), "--cache", str(CACHE / "et-test2"), *model_args,
                "--gate", "0.5", "--save-scores", str(out)]
    if name == "krisp-0.2":
        return [py, str(SCRIPTS / "eval_krisp.py"), "--checkpoint", str(model_path), "--delays", "0.2",
                "--device", "cuda", "--json", str(out.with_suffix(".json")), "--save-scores", str(out)]
    if name.startswith("krisp-r"):  # a later check: only clips whose silence reaches the delay
        return [py, str(SCRIPTS / "eval_krisp.py"), "--checkpoint", str(model_path), "--delays", name[len("krisp-r"):],
                "--reached", "--device", "cuda", "--json", str(out.with_suffix(".json")), "--save-scores", str(out)]
    if name == "smart-turn":
        if not SMART_TURN_DATA.exists():
            return "data/raw/smart-turn-test missing (python scripts/download_data.py smart-turn-test)"
        model_args = ["--model", str(model_path)] if is_onnx else ["--checkpoint", str(model_path)]
        return [py, str(SCRIPTS / "eval_onnx.py"), *model_args, "--save-scores", str(out)]
    raise ValueError(name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="registry keys or model paths")
    parser.add_argument("--sets", nargs="+", default=ALL_SETS,
                        help=f"{', '.join(ALL_SETS)}, rob-<source>-<condition>, or rob (all rob-* caches)")
    parser.add_argument("--list", action="store_true", help="only show what exists and what is missing")
    args = parser.parse_args()
    sets = []
    for s in args.sets:
        if s == "rob":
            sets += sorted(p.parent.name for p in CACHE.glob("rob-*/meta.json"))
        elif s in ALL_SETS or s.startswith("rob-"):
            sets.append(s)
        else:
            parser.error(f"unknown set {s}")
    args.sets = sets

    t0 = time.time()
    skipped = []
    for key in args.models:
        entry = find(key)
        if not entry.available:
            skipped.append(f"{key}: model file {entry.path} missing")
            continue
        is_onnx = entry.file.suffix == ".onnx"
        for name in args.sets:
            out = OUT / entry.key / f"{name}.npz"
            if out.exists():
                print(f"  have  {entry.key:<16} {name}")
                continue
            cmd = command(entry.file, is_onnx, name, out)
            if isinstance(cmd, str):
                skipped.append(f"{entry.key} / {name}: {cmd}")
                continue
            if args.list:
                print(f"  TODO  {entry.key:<16} {name}")
                continue
            print(f"\n=== {entry.key} / {name} ===", flush=True)
            subprocess.run(cmd, check=True)

    if skipped:
        print("\nskipped:")
        for s in skipped:
            print(f"  {s}")
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
