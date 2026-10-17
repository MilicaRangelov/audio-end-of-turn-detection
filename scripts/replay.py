#!/usr/bin/env python
"""Feed a recording through the streaming detector, exactly as if it were live.

The audio is pushed in 20 ms chunks, the same size the live demo reads from
the microphone, through the same eot.runtime.TurnDetector - so a replay of a
live session reproduces its decisions. It prints the event timeline and can
write it as JSON lines.

--bot marks when the bot is talking (barge-in mode), e.g. --bot 0-3.5 6-9.
When a barge-in fires, the bot is treated as stopped for the rest of that
interval, as a real bot would stop.

Usage:
    python scripts/replay.py runs/live/<session>/session.wav
    python scripts/replay.py clip.wav --bot 0-4 --play
    python scripts/replay.py clip.wav --model runs/clean-seed1/onnx/eot-int8.onnx --json events.jsonl
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.audio import decode  # noqa: E402
from eot.config import SAMPLE_RATE  # noqa: E402
from eot.runtime import EotScorer, TurnDetector, events_to_jsonl  # noqa: E402

CHUNK = SAMPLE_RATE // 50  # 20 ms


def parse_intervals(specs: list[str]) -> list[list[float]]:
    out = []
    for s in specs:
        a, b = s.split("-")
        out.append([float(a), float(b)])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", help="wav/flac file (any sample rate, mixed to mono)")
    parser.add_argument("--model", default=str(REPO_ROOT / "runs" / "clean-seed1" / "best.pt"))
    parser.add_argument("--device", default="cpu", help="cpu or cuda (PyTorch models)")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None, help="default: from calibration.json")
    parser.add_argument("--endpoint", choices=["model", "staged", "silence"], default="model")
    parser.add_argument("--stages", nargs="+", default=["0.2:0.6", "0.5:0.3"],
                        help="staged rule checks, seconds:threshold")
    parser.add_argument("--staged-fallback", type=float, default=1.0)
    parser.add_argument("--full-window", action="store_true",
                        help="old behaviour: feed the last 8 s of everything, not only the current turn")
    parser.add_argument("--silence", type=float, default=0.7, help="seconds of silence for the classic rule")
    parser.add_argument("--comfort-noise", type=float, default=0.0, help="noise RMS added to the model window")
    parser.add_argument("--bot", nargs="*", default=[], help="bot-speaking intervals, seconds: 0-3.5 6-9")
    parser.add_argument("--play", action="store_true", help="play the audio and run in real time")
    parser.add_argument("--realtime", action="store_true", help="run in real time without playing")
    parser.add_argument("--json", default=None, help="write events as JSON lines")
    args = parser.parse_args()

    audio = decode(Path(args.audio).read_bytes())
    scorer = EotScorer(args.model, device=args.device, threads=args.threads, threshold=args.threshold)
    stages = [tuple(map(float, s.split(":"))) for s in args.stages]
    detector = TurnDetector(scorer, endpoint=args.endpoint, silence_s=args.silence, comfort_noise=args.comfort_noise,
                            stages=stages, staged_fallback_s=args.staged_fallback, full_window=args.full_window)
    bot = parse_intervals(args.bot)
    stopped = [False] * len(bot)

    print(f"audio : {args.audio}  ({audio.size / SAMPLE_RATE:.1f} s)")
    print(f"model : {args.model}  threshold {scorer.threshold:.3f}  calibration {scorer.calibration}")
    detail = {"silence": f" ({args.silence:g} s)",
              "staged": f" ({' '.join(args.stages)}, fallback {args.staged_fallback:g} s)"}.get(args.endpoint, "")
    print(f"rule  : {args.endpoint}{detail}")
    if bot:
        print(f"bot   : speaking {', '.join(f'{a:g}-{b:g}s' for a, b in bot)}")
    print()

    if args.play:
        import sounddevice as sd

        sd.play(audio, SAMPLE_RATE)
    realtime = args.play or args.realtime
    t_start = time.perf_counter()

    events = []
    for i in range(0, audio.size, CHUNK):
        t = i / SAMPLE_RATE
        active = [k for k, (a, b) in enumerate(bot) if a <= t < b]
        detector.bot_speaking = bool(active) and not stopped[active[0]]
        if realtime:
            wait = t - (time.perf_counter() - t_start)
            if wait > 0:
                time.sleep(wait)
        for e in detector.push(audio[i : i + CHUNK]):
            events.append(e)
            print(e.line(), flush=True)
            if e.type == "barge_in" and active:
                stopped[active[0]] = True
    for e in detector.flush():
        events.append(e)
        print(e.line())

    counts = collections.Counter(e.type for e in events)
    decided = [e for e in events if e.compute_ms is not None]
    print(f"\n{dict(counts)}")
    if decided:
        ms = np.array([e.compute_ms for e in decided])
        print(f"model calls {len(ms)}: compute p50 {np.percentile(ms, 50):.0f} ms, max {ms.max():.0f} ms")
    if args.json:
        events_to_jsonl(events, args.json)
        print(f"events: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
