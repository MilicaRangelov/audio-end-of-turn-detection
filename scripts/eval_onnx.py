#!/usr/bin/env python
"""Run an ONNX end-of-turn model over a parquet corpus and report metrics.

Its first job is to validate itself. The published smart-turn-v3 model and the
test set it was benchmarked on are both on disk, so running one through the
other must reproduce the numbers in data/raw/smart-turn-v3/benchmarks/. Until
that matches, no number this harness produces about our own model means
anything.

Usage:
    python scripts/eval_onnx.py --limit 2000
    python scripts/eval_onnx.py --align left      # compare padding conventions
    python scripts/eval_onnx.py --json runs/smart-turn-v3.2-cpu.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import onnxruntime as ort  

from eot.data import iter_batches  
from eot.features import log_mel  #
from eot.metrics import HEADER, Result, evaluate, sigmoid  

DEFAULT_MODEL = REPO_ROOT / "data" / "raw" / "smart-turn-v3" / "smart-turn-v3.2-cpu.onnx"
DEFAULT_DATA = REPO_ROOT / "data" / "raw" / "smart-turn-test" / "data"


def flatten(result: Result) -> dict:
    d = asdict(result)
    d.pop("groups")
    return d


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="ONNX model")
    parser.add_argument("--checkpoint", default=None, help="our .pt checkpoint (instead of --model)")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--label-column", default="endpoint_bool")
    parser.add_argument("--group-by", nargs="*", default=["language", "dataset"])
    parser.add_argument("--align", choices=["right", "left"], default="right",
                        help="which end of a too-long clip to keep")
    parser.add_argument("--preproc", choices=["ours", "smart-turn"], default="ours",
                        help="'smart-turn' reproduces WhisperFeatureExtractor: pad short "
                             "clips on the RIGHT and normalise the waveform")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None, help="stop after N samples")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--mel-device", default="cuda", help="cuda or cpu")
    parser.add_argument("--output", choices=["auto", "prob", "logit"], default="auto",
                        help="how to read the model output; auto detects a "
                             "baked-in sigmoid from the value range")
    parser.add_argument("--json", default=None, help="write the full report here")
    parser.add_argument("--save-scores", default=None,
                        help="write per-clip labels/probs (.npz) for eot.stats CIs and paired tests")
    args = parser.parse_args()

    import torch

    mel_device = args.mel_device
    if mel_device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, computing features on CPU")
        mel_device = "cpu"

    if args.checkpoint:
        from eot.model import EotModel

        state = torch.load(args.checkpoint, map_location=mel_device)
        net = EotModel(REPO_ROOT / "data" / "raw" / "whisper-tiny", freeze_encoder=state["config"]["freeze"]).to(mel_device)
        net.load_state_dict(state["model"])
        net.eval()

        def run_model(features: np.ndarray) -> np.ndarray:
            with torch.no_grad(), torch.autocast(device_type=mel_device, dtype=torch.bfloat16, enabled=mel_device.startswith("cuda")):
                return net(torch.from_numpy(features).to(mel_device)).float().cpu().numpy()

        model_name = args.checkpoint
        print(f"model  : {args.checkpoint}  (torch, logits)")
    else:
        session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name

        def run_model(features: np.ndarray) -> np.ndarray:
            return np.asarray(session.run(None, {input_name: features})[0]).reshape(-1)

        model_name = args.model
        print(f"model  : {Path(args.model).name}  input {input_name} {session.get_inputs()[0].shape}")
    print(f"data   : {args.data}")
    pad_side = "end" if args.preproc == "smart-turn" else None
    normalize = args.preproc == "smart-turn"
    print(f"align  : {args.align}  preproc {args.preproc} "
          f"(pad {pad_side or chr(39) + chr(39)}, normalize {normalize})")
    print(f"feats  : {mel_device}")

    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    meta: dict[str, list[np.ndarray]] = {c: [] for c in args.group_by}

    start = time.time()
    seen = 0
    for batch in iter_batches(
        args.data,
        label_column=args.label_column,
        meta_columns=tuple(args.group_by),
        batch_size=args.batch,
        align=args.align,
        pad_side=pad_side,
        normalize=normalize,
        limit=args.limit,
    ):
        features = log_mel(batch.audio, device=mel_device).cpu().numpy().astype(np.float32)
        all_logits.append(run_model(features))
        all_labels.append(batch.labels)
        for c in args.group_by:
            meta[c].append(batch.meta[c])

        seen += batch.labels.size
        if seen % (args.batch * 20) == 0:
            rate = seen / (time.time() - start)
            print(f"  {seen:,} samples  ({rate:.0f}/s)", flush=True)

    if not all_labels:
        sys.exit("no samples read")

    labels = np.concatenate(all_labels)
    raw = np.concatenate(all_logits)

    mode = args.output
    if mode == "auto":
        mode = "prob" if float(raw.min()) >= 0.0 and float(raw.max()) <= 1.0 else "logit"
        print(f"output detected as {mode} (range {raw.min():.4f} .. {raw.max():.4f})")
    probs = raw.astype(np.float64) if mode == "prob" else sigmoid(raw)
    groups = {c: np.concatenate(v) for c, v in meta.items()}
    elapsed = time.time() - start

    result = evaluate(labels, probs, threshold=args.threshold, groups=groups)

    print(f"\n{len(labels):,} samples in {elapsed / 60:.1f} min "
          f"({len(labels) / elapsed:.0f}/s)\n")
    print(HEADER)
    print("-" * len(HEADER))
    print(result.row("OVERALL"))
    for name in args.group_by:
        rows = [(k, v) for k, v in result.groups.items() if k.startswith(f"{name}=")]
        if not rows:
            continue
        print()
        for key, res in sorted(rows, key=lambda kv: -kv[1].accuracy):
            print(res.row(key.split("=", 1)[1]))

    print(f"\nthreshold at 5% FN : {result.threshold_at_5_fn:.4f}")
    print(f"AUC-ROC            : {result.auc_roc:.4f}")
    print(f"calibration (ECE)  : {result.ece:.4f}")

    if args.save_scores:
        from eot.stats import save_scores

        save_scores(args.save_scores, labels, probs, np.arange(labels.size), groups=groups,
                    model=model_name, data=args.data)
        print(f"scores: {args.save_scores}")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "model": str(model_name),
                    "data": str(args.data),
                    "align": args.align,
                    "preproc": args.preproc,
                    "output_mode": mode,
                    "threshold": args.threshold,
                    "samples": int(labels.size),
                    "overall": flatten(result),
                    "groups": {k: flatten(v) for k, v in result.groups.items()},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
