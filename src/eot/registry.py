"""The trained models worth running live, with readable names.

One list, so the bot menu, calibrate_all.py and any later comparison agree on
what "the seed 2 model" is. Left out on purpose: the frozen-encoder gate B
model (769 trainable parameters, a pipeline test) and the leaky Easy-Turn run
(its Easy-Turn numbers are contaminated).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Entry:
    key: str
    label: str
    path: str  # relative to the repo
    reference: bool = False  # outside model: raw probability, never calibrated here

    @property
    def file(self) -> Path:
        return REPO_ROOT / self.path

    @property
    def available(self) -> bool:
        return self.file.exists()

    @property
    def calibrated(self) -> bool:
        """Same rule as EotScorer: .pt -> 'pytorch' entry, eot-fp32 falls back to it."""
        if self.reference:
            return True  # used as published
        onnx = self.file.suffix == ".onnx"
        run = self.file.parent.parent if onnx else self.file.parent
        path = run / "calibration.json"
        if not path.exists():
            return False
        entries = json.loads(path.read_text(encoding="utf-8"))
        name = self.file.stem if onnx else "pytorch"
        return name in entries or (name == "eot-fp32" and "pytorch" in entries)


MODELS = [
    Entry("current", "Current model (clean-seed1), PyTorch", "runs/clean-seed1/best.pt"),
    Entry("current-onnx", "Current model, ONNX fp32", "runs/clean-seed1/onnx/eot-fp32.onnx"),
    Entry("current-int8", "Current model, ONNX int8 (10 MB, fastest)", "runs/clean-seed1/onnx/eot-int8.onnx"),
    Entry("gate-aug", "Noise-suppression augmented (gate-aug-seed1)", "runs/gate-aug-seed1/best.pt"),
    Entry("gate-aug-onnx", "Noise-suppression augmented, ONNX fp32", "runs/gate-aug-seed1/onnx/eot-fp32.onnx"),
    Entry("gate-aug-int8", "Noise-suppression augmented, ONNX int8", "runs/gate-aug-seed1/onnx/eot-int8.onnx"),
    Entry("smart-turn", "smart-turn v3.2 (published reference)", "data/raw/smart-turn-v3/smart-turn-v3.2-cpu.onnx",
          reference=True),
    Entry("tail-swap", "Gate-aug recipe + tail swap 0.8 (no quiet-tail shortcut)", "runs/tailswap-seed1/best.pt"),
    Entry("ami", "Tail-swap recipe + AMI real meetings in the mix", "runs/ami-seed1/best.pt"),
    Entry("room", "Gate-aug recipe + simulated rooms (reverb + point-source noise) in the mix", "runs/room-seed1/best.pt"),
    Entry("room-int8", "Room-augmented, ONNX int8", "runs/room-seed1/onnx/eot-int8.onnx"),
    Entry("gate-aug-s0", "Gate-aug recipe, seed 0", "runs/gate-aug-seed0/best.pt"),
    Entry("gate-aug-s2", "Gate-aug recipe, seed 2", "runs/gate-aug-seed2/best.pt"),
    Entry("room-s0", "Room recipe, seed 0", "runs/room-seed0/best.pt"),
    Entry("room-s2", "Room recipe, seed 2", "runs/room-seed2/best.pt"),
    Entry("combo-s0", "Combined: tail swap + gate + AMI 0.30, selected on ami-dev/et-val2, seed 0",
          "runs/combo-seed0/best.pt"),
    Entry("combo-s1", "Combined recipe, seed 1", "runs/combo-seed1/best.pt"),
    Entry("combo-s2", "Combined recipe, seed 2 (chosen by validation)", "runs/combo-seed2/best.pt"),
    Entry("delay-s0", "Combined recipe + random decision delays 0.2-1.0 s (half the mix), seed 0",
          "runs/delay-seed0/best.pt"),
    Entry("delay-s1", "Random-delay recipe, seed 1", "runs/delay-seed1/best.pt"),
    Entry("delay-s2", "Random-delay recipe, seed 2", "runs/delay-seed2/best.pt"),
    Entry("wbce-s0", "Combined recipe + class-weighted BCE (pause weight 2), seed 0", "runs/wbce-seed0/best.pt"),
    Entry("wbce-s1", "Weighted-BCE recipe, seed 1", "runs/wbce-seed1/best.pt"),
    Entry("wbce-s2", "Weighted-BCE recipe, seed 2", "runs/wbce-seed2/best.pt"),
    Entry("pauc-s0", "Combined recipe + BCE + partial-AUC hinge (hardest 20% of ends), seed 0",
          "runs/pauc-seed0/best.pt"),
    Entry("pauc-s1", "Partial-AUC recipe, seed 1", "runs/pauc-seed1/best.pt"),
    Entry("pauc-s2", "Partial-AUC recipe, seed 2", "runs/pauc-seed2/best.pt"),
    Entry("base-s0", "Whisper-Base encoder, partial-AUC recipe, seed 0", "runs/base-seed0/best.pt"),
    Entry("base-s1", "Whisper-Base, partial-AUC recipe, seed 1", "runs/base-seed1/best.pt"),
    Entry("base-s2", "Whisper-Base, partial-AUC recipe, seed 2", "runs/base-seed2/best.pt"),
    Entry("small-s0", "Whisper-Small encoder, partial-AUC recipe, seed 0", "runs/small-seed0/best.pt"),
    Entry("small-s1", "Whisper-Small, partial-AUC recipe, seed 1", "runs/small-seed1/best.pt"),
    Entry("small-s2", "Whisper-Small, partial-AUC recipe, seed 2", "runs/small-seed2/best.pt"),
    Entry("small-onnx", "Whisper-Small seed 0 (chosen by validation), ONNX fp32", "runs/small-seed0/onnx/eot-fp32.onnx"),
    Entry("small-int8", "Whisper-Small seed 0, ONNX int8", "runs/small-seed0/onnx/eot-int8.onnx"),
    Entry("base-onnx","Whisper-Base seed 1 (chosen by validation), ONNX fp32", "runs/base-seed1/onnx/eot-fp32.onnx"),
    Entry("base-int8", "Whisper-Base seed 1, ONNX int8", "runs/base-seed1/onnx/eot-int8.onnx"),
    Entry("pauc-onnx", "Partial-AUC recipe seed 2, ONNX fp32", "runs/pauc-seed2/onnx/eot-fp32.onnx"),
    Entry("pauc-int8", "Partial-AUC recipe seed 2, ONNX int8", "runs/pauc-seed2/onnx/eot-int8.onnx"),
    Entry("combo-onnx", "Combined recipe seed 2, ONNX fp32", "runs/combo-seed2/onnx/eot-fp32.onnx"),
    Entry("combo-int8", "Combined recipe seed 2, ONNX int8", "runs/combo-seed2/onnx/eot-int8.onnx"),
    Entry("seed0", "Same setup, seed 0", "runs/gate-C-20260925-215507/best.pt"),
    Entry("seed2", "Same setup, seed 2", "runs/clean-seed2/best.pt"),
    Entry("mix50", "Mix 0.5/0.5 Scicom / Easy-Turn", "runs/mix50-seed0/best.pt"),
    Entry("scicom-398k", "Scicom only, 398k windows (no Easy-Turn)", "runs/gate-C-20260925-192819/best.pt"),
    Entry("reference", "First reference model, 100k Scicom", "runs/gate-C-20260915-194922/best.pt"),
    Entry("jitter", "100k Scicom, delay jitter 0-0.5 s", "runs/gate-C-20260915-202515/best.pt"),
]


def find(key_or_path: str) -> Entry:
    """A registry key, or any model path (wrapped in an ad-hoc entry)."""
    for e in MODELS:
        if e.key == key_or_path:
            return e
    p = Path(key_or_path)
    rel = p.resolve().relative_to(REPO_ROOT) if p.resolve().is_relative_to(REPO_ROOT) else p
    return Entry(p.stem, str(rel), str(rel))
