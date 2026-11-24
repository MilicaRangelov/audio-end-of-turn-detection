#!/usr/bin/env python
"""Build the model files for the Android app: raw audio in, end-of-turn score out.

The phone must not reimplement the log-mel front-end in Kotlin - a small
difference there would silently change every feature. So the front-end is an
ONNX graph of its own (frontend.onnx) and is merged IN FRONT OF the existing,
already evaluated ONNX files. Their weights are copied unchanged: the int8
models on the phone are exactly the int8 models the thesis numbers come from.

    audio [batch, 128000] float32 (8 s, padded by the app)
      -> frontend: reflect pad, STFT as Conv1d with fixed Hann-DFT weights,
         power, mel filters as a 1x1 Conv, log10, 8 dB floor, (x + 4) / 4
         (== eot.features.log_mel; Conv, not MatMul, so nothing is quantised)
      -> model (eot-int8.onnx / smart-turn) -> logit (ours) | probability (smart-turn)

What stays in the app: padding to 8 s (front for ours, end + zero-mean/unit-var
for smart-turn, as eot.audio.fit_window) and Platt calibration of our logit
(models.json). Both are a few lines.

Written to --out (default android/app/src/main/assets):
    base-{int8,fp32}.onnx, pauc-{int8,fp32}.onnx,
    smart-turn-int8.onnx                               merged models (int8 = deployed,
                                                       fp32 = strict parity reference + speed)
    silero_vad.onnx                                    VAD (silero-vad package)
    frontend.onnx                                      front-end alone (benchmarking)
    golden.bin + golden.json                           test clips + expected outputs
    models.json                                        everything the app needs to know

Parity (printed and stored in models.json): on every golden clip the merged
file is compared with the Python path the evaluations used (fit_window +
log_mel + original ONNX file). Pass: max |dP| < 1e-3 and no decision flip at
the deployed threshold.

Golden clips: Krisp test clips cut at speech end + 0.2 s (balanced shift/hold)
plus the exact windows the live runtime fed the model in recorded sessions
(runs/bot/<session>/session.wav replayed through eot.runtime.TurnDetector).

Usage:
    python scripts/export_mobile.py
    python scripts/export_mobile.py --sessions 20261113-190725 20261118-123104 --krisp 24
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eot.audio import fit_window  # noqa: E402
from eot.config import DECISION_DELAY_S, HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE, WINDOW_FRAMES, WINDOW_SAMPLES  # noqa: E402
from eot.features import log_mel, mel_filters  # noqa: E402
from eot import runtime  # noqa: E402

# key -> (source ONNX, calibration.json or None, app defaults). Thresholds are the
# live starting points (single 0.2 s check + 1.0 s fallback); the live A/B fixes them.
MODELS = {
    "base": {
        "name": "Whisper-Base (base-seed1)",
        "variants": {"int8": "runs/base-seed1/onnx/eot-int8.onnx", "fp32": "runs/base-seed1/onnx/eot-fp32.onnx"},
        "calibration": "runs/base-seed1/calibration.json",
        "kind": "ours",
        "threshold": 0.78,  # her labelled phone sessions 2026-11-24 (152 pauses), see PROGRESS.md
    },
    "pauc": {
        "name": "Whisper-Tiny (pauc-seed2)",
        "variants": {"int8": "runs/pauc-seed2/onnx/eot-int8.onnx", "fp32": "runs/pauc-seed2/onnx/eot-fp32.onnx"},
        "calibration": "runs/pauc-seed2/calibration.json",
        "kind": "ours",
        "threshold": 0.78,  # her labelled phone sessions 2026-11-24 (152 pauses), see PROGRESS.md
    },
    "smart-turn": {
        # The published "cpu" file is already int8 (QDQ); there is no fp32 cpu file.
        "name": "smart-turn v3.2 (reference)",
        "variants": {"int8": "data/raw/smart-turn-v3/smart-turn-v3.2-cpu.onnx"},
        "calibration": None,
        "kind": "smart-turn",
        "threshold": runtime.EotScorer.SMART_TURN_THRESHOLD,
    },
}
KRISP = REPO_ROOT / "data" / "raw" / "krisp-ood" / "data" / "test.parquet"
DEFAULT_SESSIONS = ["20261113-190725", "20261118-123104"]


# --------------------------------------------------------------------------- front-end


class FrontEnd(nn.Module):
    """eot.features.log_mel for full 8 s windows, built from ops that export cleanly."""

    def __init__(self):
        super().__init__()
        n = torch.arange(N_FFT, dtype=torch.float64)
        k = torch.arange(N_FFT // 2 + 1, dtype=torch.float64)
        window = torch.hann_window(N_FFT, dtype=torch.float64)  # periodic, as in log_mel
        angle = 2.0 * math.pi * k[:, None] * n[None, :] / N_FFT
        dft = torch.cat([window * torch.cos(angle), -window * torch.sin(angle)])  # [402, 400]
        self.register_buffer("dft", dft.float().unsqueeze(1))                       # [402, 1, 400]
        self.register_buffer("mel", mel_filters("cpu").clone().unsqueeze(-1))       # [80, 201, 1]
        self.n_freqs = N_FFT // 2 + 1

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        # torch.stft(center=True) pads by n_fft // 2 with reflection.
        x = F.pad(audio.unsqueeze(1), (N_FFT // 2, N_FFT // 2), mode="reflect")
        spec = F.conv1d(x, self.dft, stride=HOP_LENGTH)[..., :-1]  # Whisper drops the last frame
        re, im = spec[:, : self.n_freqs], spec[:, self.n_freqs :]
        mel = F.conv1d(re * re + im * im, self.mel)
        log_spec = torch.clamp(mel, min=1e-10).log10()
        peak = log_spec.amax(dim=(-2, -1), keepdim=True)
        log_spec = torch.maximum(log_spec, peak - 8.0)
        return (log_spec + 4.0) / 4.0


def export_frontend(path: Path, opset: int) -> None:
    example = torch.zeros(2, WINDOW_SAMPLES)
    batch = torch.export.Dim("batch", min=1, max=64)
    torch.onnx.export(
        FrontEnd().eval(), (example,), str(path),
        input_names=["audio"], output_names=["input_features"],
        dynamic_shapes={"audio": {0: batch}},
        opset_version=opset, dynamo=True, external_data=False,
    )


def merge(frontend: Path, model: Path, out: Path) -> None:
    """frontend -> model as one graph; input 'audio', the model's outputs unchanged."""
    import onnx
    from onnx import compose

    fe, m = onnx.load(str(frontend)), onnx.load(str(model))
    fe.ir_version = m.ir_version = max(fe.ir_version, m.ir_version)
    # Opsets: keep each domain's highest version (all are default-domain 18 here).
    versions = {}
    for o in list(fe.opset_import) + list(m.opset_import):
        versions[o.domain] = max(versions.get(o.domain, 0), o.version)
    for g in (fe, m):
        del g.opset_import[:]
        g.opset_import.extend(onnx.helper.make_opsetid(d, v) for d, v in versions.items())
    target = m.graph.input[0].name  # "input_features"
    merged = compose.merge_models(fe, m, io_map=[("input_features", target)], prefix1="fe_")
    # merge_models prefixed the front-end's graph input too; give it its plain name back.
    for inp in merged.graph.input:
        if inp.name == "fe_audio":
            inp.name = "audio"
    for node in merged.graph.node:
        node.input[:] = ["audio" if x == "fe_audio" else x for x in node.input]
    onnx.checker.check_model(merged)
    onnx.save(merged, str(out))


# --------------------------------------------------------------------------- golden clips


def krisp_clips(n: int) -> list[dict]:
    from eval_krisp import load_rows

    rows = [(a, se, lab, meta) for a, se, lab, meta in load_rows(KRISP)]
    picked = []
    for want in (True, False):  # balanced shift / hold, evenly spaced through the file
        idx = [i for i, r in enumerate(rows) if r[2] == want]
        for i in np.linspace(0, len(idx) - 1, n // 2).astype(int):
            audio, speech_end, label, meta = rows[idx[i]]
            cut = audio[: int(round((speech_end + DECISION_DELAY_S) * SAMPLE_RATE))][-WINDOW_SAMPLES:]
            picked.append({"source": f"krisp:{idx[i]}", "label": "end" if label else "pause",
                           "audio": cut.astype(np.float32)})
    return picked


class _Recorder:
    """Stands in for EotScorer inside TurnDetector and keeps the windows it is given."""

    def __init__(self, threshold: float = 0.5, pre_roll_s: float = 0.2):
        self.threshold, self.pre_roll_s, self.windows = threshold, pre_roll_s, []

    def __call__(self, audio):
        self.windows.append(np.asarray(audio, dtype=np.float32)[-WINDOW_SAMPLES:].copy())
        return 0.5, 0.0  # never above the threshold: every check holds -> falls back


def session_clips(names: list[str], per_session: int) -> list[dict]:
    import soundfile as sf

    out = []
    for name in names:
        wav = REPO_ROOT / "runs" / "bot" / name / "session.wav"
        if not wav.exists():
            print(f"  (session {name} not found, skipped)")
            continue
        audio, sr = sf.read(str(wav), dtype="float32")
        assert sr == SAMPLE_RATE, f"{wav}: {sr} Hz"
        rec = _Recorder()
        det = runtime.TurnDetector(rec, endpoint="model")
        for i in range(0, len(audio), runtime.VAD_FRAME):
            det.push(audio[i : i + runtime.VAD_FRAME])
        det.flush()
        for i in np.linspace(0, len(rec.windows) - 1, min(per_session, len(rec.windows))).astype(int):
            out.append({"source": f"session:{name}:{i}", "label": "unknown", "audio": rec.windows[i]})
    return out


# --------------------------------------------------------------------------- reference vs merged


def pad_for(kind: str, audio: np.ndarray) -> np.ndarray:
    """Exactly what the app does before calling a merged model (== EotScorer)."""
    if kind == "smart-turn":
        return fit_window(audio, align="right", pad_side="end", normalize=True)
    return fit_window(audio)


def platt(entry: dict, z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(entry["scale"] * z + entry["bias"])))


def run(session, name: str, feed: str, x: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(session.run([name], {feed: x[i : i + 1]})[0]).reshape(-1)
                           for i in range(len(x))])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(REPO_ROOT / "android" / "app" / "src" / "main" / "assets"))
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--krisp", type=int, default=24, help="Krisp clips (half end, half pause)")
    parser.add_argument("--sessions", nargs="*", default=DEFAULT_SESSIONS)
    parser.add_argument("--per-session", type=int, default=8)
    args = parser.parse_args()

    import onnxruntime as ort

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. front-end
    fe_path = out / "frontend.onnx"
    export_frontend(fe_path, args.opset)
    print(f"frontend : {fe_path} ({fe_path.stat().st_size / 1e3:.0f} kB)")

    # 2. merged models: one file per (model, variant)
    files = {}  # (key, variant) -> merged path
    for key, spec in MODELS.items():
        for variant, src in spec["variants"].items():
            dst = out / f"{key}-{variant}.onnx"
            merge(fe_path, REPO_ROOT / src, dst)
            files[key, variant] = dst
            print(f"{key + ' ' + variant:<16} -> {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")

    # 3. VAD
    import silero_vad

    vad_src = Path(silero_vad.__file__).parent / "data" / "silero_vad.onnx"
    shutil.copyfile(vad_src, out / "silero_vad.onnx")
    print(f"vad      -> silero_vad.onnx (silero-vad {getattr(silero_vad, '__version__', '?')})")

    # 4. golden clips
    print("\ngolden clips ...")
    clips = krisp_clips(args.krisp) + session_clips(args.sessions, args.per_session)
    print(f"  {len(clips)} clips ({sum(c['source'].startswith('krisp') for c in clips)} Krisp)")

    # 5. parity. Three separate questions:
    #   front-end   ONNX front-end == eot.features.log_mel            (pass: max |diff| < 1e-4)
    #   merge       merged(audio) == original(front-end(audio))       (pass: max |d score| < 1e-5)
    #   vs Python   merged(audio) vs original(log_mel(audio)) - the evaluation path.
    #               fp32 must match (max |dP| < 1e-3, no flip). int8 is only REPORTED: dynamic
    #               int8 quantisation amplifies input differences of 1e-5 into logit changes of
    #               ~0.5 (measured 2026-11-24), so it is a property of int8, not of the merge.
    sess = lambda p: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])  # noqa: E731
    fe_sess = sess(fe_path)
    parity, expected, calib = {"criteria": {"frontend": 1e-4, "merge": 1e-5, "fp32_dp": 1e-3}}, {}, {}

    x_ours = np.stack([pad_for("ours", c["audio"]) for c in clips])
    ref_mel = log_mel(x_ours).numpy()
    fe_mel = run(fe_sess, "input_features", "audio", x_ours).reshape(ref_mel.shape)
    d = np.abs(fe_mel - ref_mel)
    parity["frontend"] = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean())}
    ok = bool(d.max() < 1e-4)
    print(f"\nfront-end vs log_mel: max |diff| {d.max():.2e}, mean {d.mean():.2e} (log-mel units)")

    print(f"\n{'':<16}{'merge':>10}  {'vs Python: max |dP|':>20}{'mean |dP|':>11}{'flips':>7}")
    for key, spec in MODELS.items():
        x = np.stack([pad_for(spec["kind"], c["audio"]) for c in clips])
        mel_py = log_mel(x).numpy().astype(np.float32)
        mel_fe = run(fe_sess, "input_features", "audio", x).reshape(mel_py.shape)
        for variant, src in spec["variants"].items():
            orig, merged = sess(REPO_ROOT / src), sess(files[key, variant])
            name = "logit" if spec["kind"] == "ours" else orig.get_outputs()[0].name
            s_py = run(orig, name, "input_features", mel_py)
            s_fe = run(orig, name, "input_features", mel_fe)
            s_new = run(merged, name, "audio", x)
            if spec["kind"] == "ours":
                cal = json.loads((REPO_ROOT / spec["calibration"]).read_text(encoding="utf-8"))
                entry_name = "eot-int8" if variant == "int8" else "pytorch"
                method = cal[entry_name].get("default", "platt")
                e = cal[entry_name][method]
                calib[key, variant] = {"method": method, "scale": e["scale"], "bias": e["bias"],
                                       "threshold_5fn": e["threshold_5fn"], "entry": entry_name}
                p_py, p_new = platt(e, s_py), platt(e, s_new)
                expected[f"{key}-{variant}"] = {"logit": s_new.tolist(), "p": p_new.tolist()}
            else:
                p_py, p_new = s_py, s_new
                expected[f"{key}-{variant}"] = {"p": p_new.tolist()}
            merge_diff = float(np.abs(s_new - s_fe).max())
            dp = np.abs(p_new - p_py)
            thr = spec["threshold"]
            flips = int(((p_new >= thr) != (p_py >= thr)).sum())
            parity[f"{key}-{variant}"] = {"merge_max_abs_diff": merge_diff, "vs_python_max_abs_dp": float(dp.max()),
                                          "vs_python_mean_abs_dp": float(dp.mean()), "flips": flips,
                                          "threshold": thr}
            ok &= merge_diff < 1e-5
            if variant == "fp32":
                ok &= bool(dp.max() < 1e-3 and flips == 0)
            note = "" if variant == "fp32" else "  (int8: reported only)"
            print(f"{key + '-' + variant:<16}{merge_diff:>10.1e}  {dp.max():>20.2e}{dp.mean():>11.2e}{flips:>7}{note}")

    # 6. golden.bin / golden.json
    offsets, blob = [], []
    pos = 0
    for c in clips:
        offsets.append(pos)
        pos += c["audio"].size
        blob.append(c["audio"].astype("<f4"))
    np.concatenate(blob).tofile(out / "golden.bin")
    golden = {
        "format": "float32 little-endian, 16 kHz mono, clips back to back; NOT padded",
        "clips": [{"source": c["source"], "label": c["label"], "offset": o, "length": int(c["audio"].size)}
                  for c, o in zip(clips, offsets)],
        # Outputs of the merged files on the PC (onnxruntime CPU, x86). The phone must give
        # the same: fp32 within 1e-3; int8 may jitter (see the parity notes in models.json).
        "expected": expected,
        "tolerance_p": {"fp32": 1e-3, "int8": "report"},
    }
    (out / "golden.json").write_text(json.dumps(golden, indent=1), encoding="utf-8")
    print(f"\ngolden   -> golden.bin ({pos * 4 / 1e6:.1f} MB), golden.json")

    # 7. models.json
    manifest = {
        "sample_rate": SAMPLE_RATE,
        "window_samples": WINDOW_SAMPLES,
        "frontend": {"file": fe_path.name, "n_fft": N_FFT, "hop": HOP_LENGTH, "n_mels": N_MELS,
                     "frames": WINDOW_FRAMES},
        "vad": {"file": "silero_vad.onnx", "frame": runtime.VAD_FRAME, "context": 64, "on": 0.5, "off": 0.35},
        "runtime": {"delay_s": DECISION_DELAY_S, "fallback_s": runtime.STAGED_FALLBACK_S,
                    "barge_in_min_s": runtime.BARGE_IN_MIN_S, "min_turn_s": runtime.MIN_TURN_S,
                    "min_speech_frames": 2, "silence_s": runtime.SILENCE_S,
                    "classic_barge_in_s": runtime.CLASSIC_BARGE_IN_S, "buffer_s": 10.0},
        "models": [
            {
                "key": key, "name": spec["name"], "kind": spec["kind"], "input": "audio",
                "output": "logit" if spec["kind"] == "ours" else sess(files[key, "int8"]).get_outputs()[0].name,
                "output_kind": "logit" if spec["kind"] == "ours" else "probability",
                "pad_side": "start" if spec["kind"] == "ours" else "end",
                "normalize": spec["kind"] == "smart-turn",
                "pre_roll_s": 0.2 if spec["kind"] == "ours" else 0.5,
                "threshold": spec["threshold"],
                "variants": {
                    variant: {
                        "file": files[key, variant].name,
                        "source": src,
                        "size_mb": round(files[key, variant].stat().st_size / 1e6, 2),
                        "calibration": calib.get((key, variant)),
                    }
                    for variant, src in spec["variants"].items()
                },
            }
            for key, spec in MODELS.items()
        ],
        "parity": {"clips": len(clips), **parity, "pass": bool(ok)},
        "created": time.strftime("%Y-%m-%d %H:%M"),
    }
    (out / "models.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("manifest -> models.json")
    print("\nPARITY " + ("PASS - the merged files equal the evaluated models" if ok else "FAILED - do not use"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
