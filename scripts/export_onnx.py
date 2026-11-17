#!/usr/bin/env python
"""Export a checkpoint to ONNX (fp32 and int8) and check it against PyTorch.

The ONNX model has the same interface as the published smart-turn-v3:
input `input_features` float32 [batch, 80, 800] log-mel (eot.features.log_mel),
first output `probability` float32 [batch], with the sigmoid baked into the
graph. A second output `logit` carries the raw score: calibration
(scripts/calibrate.py) is fitted on it and applied by the runtime from
<run>/calibration.json, so calibrating never requires a re-export. Recovering
the logit from a float32 probability would saturate at |logit| ~ 17.

Two files are written next to the checkpoint, in <run>/onnx/:
    eot-fp32.onnx   exact copy of the PyTorch model
    eot-int8.onnx   dynamic int8 quantisation of the weights (onnxruntime)

The parity check scores the same cached windows with PyTorch (fp32, CPU) and
with both ONNX files. fp32 must match to ~1e-4. int8 shifts the probabilities
(mean ~0.03) while keeping their ranking, so its AUC is unchanged but a
threshold tuned on fp32 does not carry over - tune it on the int8 model. Its
real cost is measured with eval_cache.py on full caches.

Usage:
    python scripts/export_onnx.py --checkpoint runs/clean-seed1/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.cache import open_cache  # noqa: E402
from eot.config import N_MELS, WINDOW_FRAMES  # noqa: E402
from eot.model import EotModel, whisper_dir_for  # noqa: E402

WHISPER = REPO_ROOT / "data" / "raw" / "whisper-tiny"


class Exported(nn.Module):
    """EotModel returning (probability, logit), the sigmoid inside the graph."""

    def __init__(self, net: EotModel):
        super().__init__()
        self.net = net

    def forward(self, input_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logit = self.net(input_features)
        return torch.sigmoid(logit), logit


def load(checkpoint: str) -> EotModel:
    state = torch.load(checkpoint, map_location="cpu")
    net = EotModel(whisper_dir_for(state), freeze_encoder=state["config"]["freeze"])
    net.load_state_dict(state["model"])
    return net.eval()


def export(model: nn.Module, path: Path, opset: int) -> None:
    example = torch.zeros(2, N_MELS, WINDOW_FRAMES)
    batch = torch.export.Dim("batch", min=1, max=4096)
    torch.onnx.export(
        model,
        (example,),
        str(path),
        input_names=["input_features"],
        output_names=["probability", "logit"],
        dynamic_shapes={"input_features": {0: batch}},
        opset_version=opset,
        dynamo=True,
        external_data=False,
    )


def quantize(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    # The exporter's shape annotations fail the quantizer's own shape
    # inference (head Gemm: 768 vs 1); onnxruntime's pre-processing step
    # re-infers them and is what it recommends before quantizing anyway.
    # Only MatMul is quantised. Quantising the two front-end convolutions too
    # (the default) made the model SLOWER than fp32 on CPU (22 vs 13 ms per
    # window, ConvInteger is slow) for no accuracy gain; MatMul-only ran at
    # 9 ms with the same AUC (3,000 val windows, 2026-10-10).
    pre = dst.with_name("_pre.onnx")
    try:
        quant_pre_process(str(src), str(pre))
        quantize_dynamic(str(pre), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
    finally:
        pre.unlink(missing_ok=True)


def onnx_probs(path: Path, mel: np.ndarray, batch: int) -> np.ndarray:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = [session.run(None, {"input_features": mel[i : i + batch]})[0].reshape(-1)
           for i in range(0, len(mel), batch)]
    return np.concatenate(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None, help="output directory (default <run>/onnx)")
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--check-cache", default=str(REPO_ROOT / "data" / "cache" / "val"))
    parser.add_argument("--check-n", type=int, default=512, help="windows used for the parity check")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    out = Path(args.out) if args.out else Path(args.checkpoint).parent / "onnx"
    out.mkdir(parents=True, exist_ok=True)
    fp32, int8 = out / "eot-fp32.onnx", out / "eot-int8.onnx"

    model = Exported(load(args.checkpoint)).eval()

    t0 = time.time()
    export(model, fp32, args.opset)
    print(f"fp32 : {fp32}  ({fp32.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f}s)")
    t0 = time.time()
    quantize(fp32, int8)
    print(f"int8 : {int8}  ({int8.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f}s)")

    # Parity: evenly spaced windows, so both classes and all languages appear.
    cache = open_cache(args.check_cache)
    rows = np.linspace(0, len(cache) - 1, min(args.check_n, len(cache))).astype(np.int64)
    mel = np.asarray(cache.mel[rows], dtype=np.float32)
    with torch.no_grad():
        ref = np.concatenate([model(torch.from_numpy(mel[i : i + args.batch]))[0].numpy()
                              for i in range(0, len(mel), args.batch)])

    print(f"\nparity on {len(rows)} windows of {Path(args.check_cache).name} "
          f"(probabilities, PyTorch fp32 CPU = reference)")
    print(f"{'':>6}{'max |diff|':>12}{'mean |diff|':>13}{'decision flips @0.5':>22}")
    parity = {}
    for name, path in (("fp32", fp32), ("int8", int8)):
        p = onnx_probs(path, mel, args.batch)
        diff = np.abs(p - ref)
        flips = int(((p >= 0.5) != (ref >= 0.5)).sum())
        parity[name] = {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()), "flips_at_0.5": flips}
        print(f"{name:>6}{diff.max():>12.2e}{diff.mean():>13.2e}{flips:>15} / {len(rows)}")

    ok = parity["fp32"]["max_abs_diff"] < 1e-3
    print("\nfp32 export " + ("matches PyTorch" if ok else "DOES NOT match PyTorch - do not use it"))

    meta = {
        "checkpoint": str(args.checkpoint),
        "opset": args.opset,
        "input": {"name": "input_features", "shape": ["batch", N_MELS, WINDOW_FRAMES],
                  "dtype": "float32", "features": "eot.features.log_mel"},
        "outputs": [{"name": "probability", "shape": ["batch"], "sigmoid": "in graph"},
                    {"name": "logit", "shape": ["batch"]}],
        "files": {"fp32": fp32.name, "int8": int8.name},
        "size_mb": {"fp32": fp32.stat().st_size / 1e6, "int8": int8.stat().st_size / 1e6},
        "parity": {"cache": args.check_cache, "windows": int(len(rows)), **parity},
    }
    (out / "export.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"meta : {out / 'export.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
