#!/usr/bin/env python
"""Silero VAD: the ONNX file the phone uses vs the JIT model the PC runtime uses.

The Android app runs silero_vad.onnx (same silero-vad 6.2.3 release) through
ONNX Runtime. `OnnxVad` below does exactly what the Kotlin port does, nothing
borrowed from the silero package: each 512-sample frame is prefixed with the
previous 64 samples (zeros at the start), the recurrent state [2, 1, 128] is
carried over, sr is an int64 scalar, and the same hysteresis as
eot.runtime.SileroVad (on 0.5 / off 0.35).

Compared on recorded sessions (runs/bot/<session>/session.wav):
  frames   per-frame speech probability, and the speech flag after hysteresis
  events   eot.runtime.TurnDetector in silence mode (VAD-driven events only):
           speech_start / speech_end / end_of_turn must be identical

Pass: identical event lists on every session.

Usage:
    python scripts/vad_parity.py
    python scripts/vad_parity.py --sessions 20261113-190725 20261118-123104 --dump-frames out.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot import runtime  # noqa: E402
from eot.config import SAMPLE_RATE  # noqa: E402

DEFAULT_SESSIONS = ["20261113-190725", "20261118-123104", "20261118-000558", "20261117-235936"]
CONTEXT = 64


class OnnxVad:
    """Same interface as eot.runtime.SileroVad, ONNX inside - the reference for VadOnnx.kt."""

    def __init__(self, path: Path, on: float = 0.5, off: float = 0.35):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.on, self.off = on, off
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(CONTEXT, dtype=np.float32)
        self.active = False

    def __call__(self, frame: np.ndarray) -> tuple[bool, float]:
        x = np.concatenate([self.context, frame.astype(np.float32)])[None, :]
        out, self.state = self.session.run(None, {"input": x, "state": self.state,
                                                  "sr": np.array(SAMPLE_RATE, dtype=np.int64)})
        self.context = x[0, -CONTEXT:].copy()
        prob = float(np.asarray(out).reshape(-1)[0])
        self.active = prob >= (self.off if self.active else self.on)
        return self.active, prob


def frames(audio: np.ndarray):
    for i in range(0, len(audio) - runtime.VAD_FRAME + 1, runtime.VAD_FRAME):
        yield audio[i : i + runtime.VAD_FRAME]


def events(vad, audio: np.ndarray) -> list[tuple]:
    det = runtime.TurnDetector(None, vad=vad, endpoint="silence")
    ev = []
    for i in range(0, len(audio), runtime.VAD_FRAME):
        ev += det.push(audio[i : i + runtime.VAD_FRAME])
    ev += det.flush()
    return [(e.type, e.t, e.reason) for e in ev]


def main() -> int:
    import silero_vad
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", nargs="*", default=DEFAULT_SESSIONS)
    parser.add_argument("--onnx", default=str(Path(silero_vad.__file__).parent / "data" / "silero_vad.onnx"))
    parser.add_argument("--dump-frames", default=None, help="save per-frame probabilities (npz)")
    args = parser.parse_args()

    ok, dump = True, {}
    print(f"{'session':<18}{'frames':>8}{'max |dp|':>10}{'mean |dp|':>11}{'flag diff':>11}{'events':>8}  same events")
    for name in args.sessions:
        wav = REPO_ROOT / "runs" / "bot" / name / "session.wav"
        if not wav.exists():
            print(f"{name:<18} (not found, skipped)")
            continue
        audio, sr = sf.read(str(wav), dtype="float32")
        assert sr == SAMPLE_RATE

        jit, onx = runtime.SileroVad(), OnnxVad(Path(args.onnx))
        pj, po, fj, fo = [], [], [], []
        for f in frames(audio):
            a, p = jit(f)
            b, q = onx(f)
            pj.append(p), po.append(q), fj.append(a), fo.append(b)
        pj, po = np.array(pj), np.array(po)
        flag_diff = int((np.array(fj) != np.array(fo)).sum())
        dump[name] = np.stack([pj, po])

        ev_j = events(runtime.SileroVad(), audio)
        ev_o = events(OnnxVad(Path(args.onnx)), audio)
        same = ev_j == ev_o
        ok &= same
        print(f"{name:<18}{len(pj):>8}{np.abs(pj - po).max():>10.2e}{np.abs(pj - po).mean():>11.2e}"
              f"{flag_diff:>11}{len(ev_j):>8}  {'yes' if same else 'NO'}")
        if not same:
            for k, (x, y) in enumerate(zip(ev_j, ev_o)):
                if x != y:
                    print(f"    first difference at event {k}: jit {x} vs onnx {y}")
                    break
            if len(ev_j) != len(ev_o):
                print(f"    event count jit {len(ev_j)} vs onnx {len(ev_o)}")

    if args.dump_frames:
        np.savez(args.dump_frames, **dump)
    print("\nVAD PARITY " + ("PASS - the ONNX VAD drives the same events" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
