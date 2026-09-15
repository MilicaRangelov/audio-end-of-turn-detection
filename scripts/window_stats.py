#!/usr/bin/env python
"""Count the windows the cut rule would produce, per language and split.

Reads only metadata columns, so it runs over the whole corpus in seconds and
can be re-run whenever the cut parameters change.

Usage:
    python scripts/window_stats.py
    python scripts/window_stats.py --min-pause 0.3
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.config import DECISION_DELAY_S  # noqa: E402
from eot.windows import derive_windows  # noqa: E402

RAW = REPO_ROOT / "data" / "raw"
def split_of(path: Path) -> str:
    """Files directly under data/ are training data; the named subfolders are not."""
    parent = path.parent.name
    return parent if parent in ("train", "validation", "test") else "train"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-pause", type=float, default=DECISION_DELAY_S)
    parser.add_argument("--delay", type=float, default=DECISION_DELAY_S)
    parser.add_argument("--json", default=str(REPO_ROOT / "data" / "window_stats.json"))
    args = parser.parse_args()

    stats: dict = collections.defaultdict(lambda: collections.Counter())
    pauses: list[float] = []

    for lang_dir in sorted(RAW.glob("scicom-*")):
        if lang_dir.name == "scicom-eval":
            continue
        for path in sorted(lang_dir.rglob("*.parquet")):
            table = pq.read_table(path, columns=["language", "duration", "silence_spans"])
            key = (table.column("language")[0].as_py(), split_of(path))
            for dur, spans in zip(table.column("duration").to_pylist(), table.column("silence_spans").to_pylist()):
                stats[key]["rows"] += 1
                # offset is per-row from audio length; irrelevant for counting
                ws = derive_windows(spans or [], dur, 0.0, delay_s=args.delay, min_pause_s=args.min_pause)
                if not ws:
                    stats[key]["rows_dropped"] += 1
                for w in ws:
                    stats[key]["pos" if w.label else "neg"] += 1
                    if w.kind == "interior":
                        pauses.append(w.pause_s)

    print(f"delay {args.delay:.2f}s, min interior pause {args.min_pause:.2f}s\n")
    header = f"{'lang':<6}{'split':<12}{'rows':>9}{'dropped':>9}{'pos':>9}{'neg':>9}{'neg/pos':>9}{'windows':>10}"
    print(header)
    print("-" * len(header))
    totals = collections.Counter()
    for (lang, split), c in sorted(stats.items()):
        n = c["pos"] + c["neg"]
        ratio = c["neg"] / c["pos"] if c["pos"] else float("nan")
        print(f"{lang:<6}{split:<12}{c['rows']:>9,}{c['rows_dropped']:>9,}{c['pos']:>9,}{c['neg']:>9,}{ratio:>9.2f}{n:>10,}")
        for k, v in c.items():
            totals[(split, k)] += v
    print()
    for split in ("train", "validation", "test"):
        p, ng = totals[(split, "pos")], totals[(split, "neg")]
        if p:
            print(f"{split:<12} rows {totals[(split, 'rows')]:>9,}   pos {p:>9,}   neg {ng:>9,}   neg/pos {ng / p:.2f}   windows {p + ng:>9,}")

    pa = np.array(pauses)
    print(f"\ninterior pauses used as negatives: n={len(pa):,}  "
          f"p50={np.percentile(pa, 50):.2f}s  p90={np.percentile(pa, 90):.2f}s  max={pa.max():.2f}s")

    out = Path(args.json)
    out.write_text(json.dumps({
        "delay_s": args.delay,
        "min_pause_s": args.min_pause,
        "per_language_split": {f"{l}/{s}": dict(c) for (l, s), c in sorted(stats.items())},
    }, indent=2), encoding="utf-8")
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
