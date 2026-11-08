#!/usr/bin/env python
"""Export whole Scicom test utterances as wav files, for listening and replay.

Used for the unseen-language check: the utterances come from the Scicom test
split of a language the model never trained on, and each one is written whole,
with its pauses, so scripts/replay.py can push it through the live detector and
show where it would have answered. A sidecar .json keeps the words and the
silence spans: the last span is the true end of the turn, the others are
pauses inside the utterance.

Utterances with at least one pause inside are preferred (they are the ones that
can go wrong).

Usage:
    python scripts/export_clips.py --language ja --n 20
    python scripts/replay.py runs/clips/ja/<id>.wav --play
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from build_cache import split_files  # noqa: E402
from eot.audio import decode  # noqa: E402
from eot.config import SAMPLE_RATE  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--language", required=True, help="Scicom code: de fr it pt ja ko th tr (or a trained one)")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--min-pause", type=float, default=0.3, help="an inside pause at least this long")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="default runs/clips/<language>")
    args = parser.parse_args()

    out = Path(args.out or REPO_ROOT / "runs" / "clips" / args.language)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    candidates = []
    for path in split_files(args.language, args.split):
        t = pq.read_table(path, columns=["id", "duration", "silence_spans"])
        for i, (uid, dur, spans) in enumerate(zip(t.column("id").to_pylist(), t.column("duration").to_pylist(),
                                                  t.column("silence_spans").to_pylist())):
            spans = spans or []
            inside = [s for s in spans[:-1] if s["end"] - s["start"] >= args.min_pause] if spans else []
            candidates.append((len(inside) > 0, str(path), i, uid))
    with_pause = [c for c in candidates if c[0]]
    rng.shuffle(with_pause)
    chosen = with_pause[: args.n]
    print(f"{args.language}: {len(candidates):,} utterances, {len(with_pause):,} with an inside pause "
          f">= {args.min_pause}s; writing {len(chosen)}")

    by_file: dict[str, list[int]] = {}
    for _, path, i, _ in chosen:
        by_file.setdefault(path, []).append(i)
    for path, rows in by_file.items():
        t = pq.read_table(path).take(rows)
        for rec in t.to_pylist():
            audio = decode(rec["audio"]["bytes"])
            name = str(rec["id"]).replace("/", "_")
            sf.write(out / f"{name}.wav", audio, SAMPLE_RATE)
            (out / f"{name}.json").write_text(json.dumps({
                "id": rec["id"], "language": rec.get("language"), "duration": rec["duration"],
                "silence_spans": rec["silence_spans"], "words": rec.get("words"),
                "note": "last silence span = end of turn; earlier spans = pauses inside the utterance",
            }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
