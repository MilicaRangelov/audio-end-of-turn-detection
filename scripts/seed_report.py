#!/usr/bin/env python
"""Evaluate several runs of one configuration and report mean and spread.

One run per configuration cannot separate a real effect from luck: the same
setup trained twice moved Krisp by ~0.05. This script scores every run on the
same five evaluations, then prints each run and the mean +- standard deviation,
so later comparisons can be judged against the seed-to-seed spread.

Evaluations (AUC-ROC), each cached as runs/<run>/eval/<name>.json and skipped
if already there:
    scicom-val      data/cache/val          in-domain
    et-official     data/cache/et-test      Easy-Turn official test (700 real)
    et-clean        data/cache/et-test2     Easy-Turn speaker-disjoint held-out
    krisp-0.2       Krisp at 0.2 s          never trained on
    smart-turn      smart-turn-v3.2 test    never trained on

Usage:
    python scripts/seed_report.py --runs runs/gate-C-20260925-215507 runs/clean-seed1 runs/clean-seed2
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = REPO_ROOT / "scripts"
CACHE = REPO_ROOT / "data" / "cache"


def commands(ckpt: str, out: Path) -> dict[str, list[str]]:
    """name -> command writing out/<name>.json"""
    py = sys.executable
    return {
        "scicom-val": [py, str(SCRIPTS / "eval_cache.py"), "--cache", str(CACHE / "val"),
                       "--checkpoint", ckpt, "--json", str(out / "scicom-val.json")],
        "et-official": [py, str(SCRIPTS / "eval_cache.py"), "--cache", str(CACHE / "et-test"),
                        "--checkpoint", ckpt, "--json", str(out / "et-official.json")],
        "et-clean": [py, str(SCRIPTS / "eval_cache.py"), "--cache", str(CACHE / "et-test2"),
                     "--checkpoint", ckpt, "--json", str(out / "et-clean.json")],
        "krisp-0.2": [py, str(SCRIPTS / "eval_krisp.py"), "--checkpoint", ckpt, "--delays", "0.2",
                      "--device", "cuda", "--json", str(out / "krisp-0.2.json")],
        "smart-turn": [py, str(SCRIPTS / "eval_onnx.py"), "--checkpoint", ckpt,
                       "--json", str(out / "smart-turn.json")],
    }


def auc_of(name: str, path: Path) -> float:
    d = json.loads(path.read_text(encoding="utf-8"))
    if name == "krisp-0.2":
        return d["by_delay"]["0.20"]["model"]["auc_roc"]
    if name == "smart-turn":
        return d["overall"]["auc_roc"]
    return d["auc_roc"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="run directories holding best.pt")
    parser.add_argument("--only", nargs="*", default=None, help="subset of evaluation names")
    parser.add_argument("--json", default=str(REPO_ROOT / "runs" / "seed-report.json"))
    args = parser.parse_args()

    t0 = time.time()
    table: dict[str, dict[str, float]] = {}
    names: list[str] = []
    for run in args.runs:
        run = Path(run)
        ckpt = run / "best.pt"
        if not ckpt.exists():
            sys.exit(f"{ckpt} not found")
        out = run / "eval"
        out.mkdir(exist_ok=True)
        cmds = commands(str(ckpt), out)
        names = [n for n in cmds if args.only is None or n in args.only]
        table[run.name] = {}
        for name in names:
            path = out / f"{name}.json"
            if not path.exists():
                print(f"\n=== {run.name}: {name} ===", flush=True)
                subprocess.run(cmds[name], check=True)
            table[run.name][name] = auc_of(name, path)

    width = max(len(r) for r in table) + 2
    head = f"{'run':<{width}}" + "".join(f"{n:>13}" for n in names)
    print(f"\nAUC-ROC\n{head}\n" + "-" * len(head))
    for run, row in table.items():
        print(f"{run:<{width}}" + "".join(f"{row[n]:>13.3f}" for n in names))
    print("-" * len(head))
    stats = {}
    for n in names:
        v = np.array([row[n] for row in table.values()])
        stats[n] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
                    "min": float(v.min()), "max": float(v.max())}
    print(f"{'mean':<{width}}" + "".join(f"{stats[n]['mean']:>13.3f}" for n in names))
    print(f"{'std':<{width}}" + "".join(f"{stats[n]['std']:>13.3f}" for n in names))
    print(f"{'max - min':<{width}}" + "".join(f"{stats[n]['max'] - stats[n]['min']:>13.3f}" for n in names))

    Path(args.json).write_text(json.dumps({"runs": table, "stats": stats}, indent=2), encoding="utf-8")
    print(f"\nreport: {args.json}   ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
