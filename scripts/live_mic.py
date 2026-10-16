#!/usr/bin/env python
"""Live end-of-turn detection from the microphone.

Speak; the console shows every decision as it happens. The detector is
eot.runtime.TurnDetector, the same one replay.py uses, and the whole session
is saved so it can be replayed and re-scored later:

    runs/live/<timestamp>/session.wav     everything the microphone heard, 16 kHz
    runs/live/<timestamp>/events.jsonl    every event, with your marks
    runs/live/<timestamp>/summary.json    counts and error marks per decision type

Keys (in this console window):
    w   the LAST decision was wrong (hold / end_of_turn / barge_in / backchannel)
    b   toggle "bot speaking" - simulates the bot talking, for barge-in tests
    q   quit and save

Decision lag = how long after the decision instant (speech end + 200 ms) the
event was printed: model compute plus audio block buffering.

Usage:
    python scripts/live_mic.py --list-devices
    python scripts/live_mic.py
    python scripts/live_mic.py --device 11 --model runs/clean-seed1/onnx/eot-int8.onnx
"""

from __future__ import annotations

import argparse
import collections
import json
import queue
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.config import SAMPLE_RATE  # noqa: E402
from eot.runtime import EotScorer, TurnDetector  # noqa: E402

BLOCK_S = 0.02
DECISIONS = ("hold", "end_of_turn", "barge_in", "backchannel")


class Decimator:
    """Streaming integer-factor downsampler (windowed-sinc low-pass, state kept across blocks).

    Only used when the device cannot open at 16 kHz directly (e.g. 48 kHz only).
    """

    def __init__(self, factor: int, taps: int = 101):
        self.k = factor
        n = np.arange(taps) - (taps - 1) / 2
        cutoff = 0.45 / factor  # just below the new Nyquist, in cycles/sample
        h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
        self.h = (h / h.sum()).astype(np.float32)
        self.state = np.zeros(taps - 1, dtype=np.float32)
        self.phase = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = np.convolve(np.concatenate([self.state, x]), self.h, mode="valid")
        self.state = np.concatenate([self.state, x])[-(self.h.size - 1):]
        out = y[self.phase :: self.k]
        self.phase = (self.phase - y.size) % self.k
        return out.astype(np.float32)


def read_key() -> str | None:
    try:
        import msvcrt
    except ImportError:  # not Windows: no single-key input, Ctrl+C still quits
        return None
    if msvcrt.kbhit():
        return msvcrt.getwch().lower()
    return None


def open_stream(sd, device, callback):
    """Open at 16 kHz if the device allows it, otherwise at its native rate."""
    try:
        sd.check_input_settings(device=device, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        rate = SAMPLE_RATE
    except Exception:
        rate = int(sd.query_devices(device, "input")["default_samplerate"])
        if rate % SAMPLE_RATE:
            sys.exit(f"device rate {rate} Hz is not a multiple of {SAMPLE_RATE} - pick another device")
    stream = sd.InputStream(device=device, samplerate=rate, channels=1, dtype="float32",
                            blocksize=int(rate * BLOCK_S), callback=callback)
    return stream, rate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--device", default=None, help="input device index or name (default: system default)")
    parser.add_argument("--model", default=str(REPO_ROOT / "runs" / "clean-seed1" / "best.pt"))
    parser.add_argument("--torch-device", default="cpu", help="cpu or cuda (PyTorch models)")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=None, help="default: from calibration.json")
    parser.add_argument("--out", default=str(REPO_ROOT / "runs" / "live"))
    parser.add_argument("--verbose", action="store_true",
                        help="also print speech_end / resume (every VAD gap, even 60 ms ones); "
                             "they are always written to events.jsonl")
    args = parser.parse_args()

    import sounddevice as sd
    import soundfile as sf

    if args.list_devices:
        print(sd.query_devices())
        return 0
    device = int(args.device) if args.device and args.device.isdigit() else args.device
    try:
        name = sd.query_devices(device, "input")["name"]
    except Exception as e:
        sys.exit(f"no usable input device ({e}). Connect a microphone, or pick one with "
                 f"--device (see --list-devices).")

    scorer = EotScorer(args.model, device=args.torch_device, threads=args.threads, threshold=args.threshold)
    detector = TurnDetector(scorer)

    session = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    session.mkdir(parents=True, exist_ok=True)
    wav = sf.SoundFile(session / "session.wav", "w", samplerate=SAMPLE_RATE, channels=1, subtype="PCM_16")

    blocks: queue.Queue = queue.Queue()

    def callback(indata, frames, t, status):
        blocks.put(indata[:, 0].copy())

    stream, rate = open_stream(sd, device, callback)
    resample = Decimator(rate // SAMPLE_RATE) if rate != SAMPLE_RATE else None

    print(f"mic   : {name}  ({rate} Hz{' -> 16000' if resample else ''})")
    print(f"model : {args.model}  threshold {scorer.threshold:.3f}  calibration {scorer.calibration}")
    print(f"saving: {session}")
    print("keys  : w = last decision wrong   b = toggle bot speaking   q = quit\n")

    events, last_decision, marks = [], None, 0
    t0_wall, pushed = None, 0
    try:
        with stream:
            while True:
                key = read_key()
                if key == "q":
                    break
                if key == "b":
                    detector.bot_speaking = not detector.bot_speaking
                    print(f"           -- bot {'SPEAKING' if detector.bot_speaking else 'silent'} --")
                if key == "w" and last_decision is not None:
                    last_decision["wrong"] = True
                    marks += 1
                    print(f"           -- marked wrong: {last_decision['type']} at {last_decision['t']:.2f}s --")
                try:
                    block = blocks.get(timeout=0.05)
                except queue.Empty:
                    continue
                if t0_wall is None:
                    t0_wall = time.perf_counter()
                if resample:
                    block = resample(block)
                wav.write(block)
                pushed += block.size
                for e in detector.push(block):
                    d = asdict(e)
                    # audio that had to arrive after the decision instant (VAD frame
                    # and block granularity) + model compute
                    d["lag_ms"] = round((pushed / SAMPLE_RATE - e.t) * 1000 + (e.compute_ms or 0))
                    events.append(d)
                    lag = f"  lag {d['lag_ms']} ms" if e.compute_ms is not None else ""
                    if args.verbose or e.type not in ("speech_end", "resume"):
                        print(e.line() + lag, flush=True)
                    if e.type in DECISIONS:
                        last_decision = d
                        if e.type == "barge_in":
                            detector.bot_speaking = False
                            print("           -- bot stops (barge-in) --")
    except KeyboardInterrupt:
        pass
    finally:
        wav.close()

    with open(session / "events.jsonl", "w", encoding="utf-8") as f:
        for d in events:
            f.write(json.dumps(d) + "\n")
    per_type = collections.defaultdict(lambda: {"n": 0, "wrong": 0})
    for d in events:
        if d["type"] in DECISIONS:
            key = d["type"] + (f" ({d['reason']})" if d["reason"] else "")
            per_type[key]["n"] += 1
            per_type[key]["wrong"] += int(d.get("wrong", False))
    lags = [d["lag_ms"] for d in events if d["compute_ms"] is not None]
    summary = {"seconds": pushed / SAMPLE_RATE, "model": args.model, "threshold": scorer.threshold,
               "decisions": dict(per_type), "marked_wrong": marks,
               "lag_ms_p50": float(np.percentile(lags, 50)) if lags else None}
    (session / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{pushed / SAMPLE_RATE:.0f} s recorded")
    for k, v in sorted(per_type.items()):
        print(f"  {k:<26}{v['n']:>4}   marked wrong {v['wrong']}")
    print(f"saved {session}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
