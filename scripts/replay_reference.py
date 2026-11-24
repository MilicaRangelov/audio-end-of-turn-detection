#!/usr/bin/env python
"""Expected TurnDetector events for the Android unit tests (the Kotlin port must match).

Each recorded session is replayed through eot.runtime.TurnDetector with the
ONNX VAD (scripts/vad_parity.py: same events as the JIT VAD) and, for the model
rules, the fp32 ONNX files. fp32 is used because the merged fp32 files on the
phone equal it to ~4e-6 in P; int8 jitters by ~0.01 (export_mobile.py), which
could flip a decision that sits right at the threshold and fail the test for a
reason that is not a bug in the port.

Written to android/testdata/ (git-ignored - it contains her voice):
    <session>.wav                      the session audio, 16 kHz mono
    <session>.<rule>.json              {"config": ..., "events": [...]}
rules:
    silence          classic voice bot, 0.7 s silence (VAD only)
    pauc-fp32        single 0.2 s check (P >= 0.83) + 1.0 s fallback, as live
    base-fp32        single 0.2 s check (P >= 0.80) + 1.0 s fallback
    pauc-fp32-bot    as pauc-fp32 with bot_speaking=True throughout (barge-in path)

Usage:
    python scripts/replay_reference.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eot import runtime  # noqa: E402
from vad_parity import OnnxVad  # noqa: E402

OUT = REPO_ROOT / "android" / "testdata"
VAD = REPO_ROOT / "android" / "app" / "src" / "main" / "assets" / "silero_vad.onnx"
DEFAULT_SESSIONS = ["20261113-190725", "20261118-123104"]
RULES = {
    "silence": {"model": None, "endpoint": "silence", "threshold": None, "bot": False},
    "pauc-fp32": {"model": "runs/pauc-seed2/onnx/eot-fp32.onnx", "endpoint": "staged", "threshold": 0.83, "bot": False},
    "base-fp32": {"model": "runs/base-seed1/onnx/eot-fp32.onnx", "endpoint": "staged", "threshold": 0.80, "bot": False},
    "pauc-fp32-bot": {"model": "runs/pauc-seed2/onnx/eot-fp32.onnx", "endpoint": "staged", "threshold": 0.83, "bot": True},
}


def main() -> int:
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", nargs="*", default=DEFAULT_SESSIONS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    scorers = {}
    for name in args.sessions:
        wav = REPO_ROOT / "runs" / "bot" / name / "session.wav"
        audio, sr = sf.read(str(wav), dtype="float32")
        assert sr == 16000
        shutil.copyfile(wav, OUT / f"{name}.wav")
        for rule, spec in RULES.items():
            scorer = None
            if spec["model"]:
                scorer = scorers.get(spec["model"]) or runtime.EotScorer(REPO_ROOT / spec["model"])
                scorers[spec["model"]] = scorer
            det = runtime.TurnDetector(scorer, vad=OnnxVad(VAD), endpoint=spec["endpoint"],
                                       stages=((0.2, spec["threshold"] or 0.5),),
                                       staged_fallback_s=runtime.STAGED_FALLBACK_S)
            det.bot_speaking = spec["bot"]
            events = []
            for i in range(0, len(audio), runtime.VAD_FRAME):
                events += det.push(audio[i : i + runtime.VAD_FRAME])
            events += det.flush()
            config = {"endpoint": spec["endpoint"], "stages": [[0.2, spec["threshold"]]] if spec["threshold"] else [],
                      "staged_fallback_s": runtime.STAGED_FALLBACK_S, "bot_speaking": spec["bot"],
                      "model_file": Path(spec["model"]).name if spec["model"] else None,
                      "app_model": rule.replace("-bot", "") if spec["model"] else None,
                      "calibration": scorer.calibration if scorer else None,
                      "chunk": runtime.VAD_FRAME}
            rows = [{k: v for k, v in asdict(e).items() if k != "compute_ms"} for e in events]
            (OUT / f"{name}.{rule}.json").write_text(json.dumps({"config": config, "events": rows}, indent=1),
                                                     encoding="utf-8")
            kinds = {}
            for e in events:
                kinds[e.type] = kinds.get(e.type, 0) + 1
            print(f"{name} {rule:<14} {len(events):>4} events  {kinds}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
