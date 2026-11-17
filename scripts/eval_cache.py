#!/usr/bin/env python
"""Score a model on a mel cache, per language.

Works for our own checkpoints (.pt) and for any ONNX model that takes
[batch, 80, 800] log-mel - which includes the published smart-turn-v3. Because
both are scored on identical cached features, the comparison is exact: same
windows, same cut rule, same front-end.

Usage:
    python scripts/eval_cache.py --cache data/cache/val --checkpoint runs/gate-B-.../best.pt
    python scripts/eval_cache.py --cache data/cache/val --onnx data/raw/smart-turn-v3/smart-turn-v3.2-cpu.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.cache import open_cache  # noqa: E402
from eot.metrics import HEADER, evaluate, sigmoid  # noqa: E402

WHISPER = REPO_ROOT / "data" / "raw" / "whisper-tiny"


def score_checkpoint(path: str, mel: np.memmap, batch: int, gate: float | None = None) -> np.ndarray:
    from eot.model import EotModel, whisper_dir_for

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(path, map_location=device)
    model = EotModel(whisper_dir_for(state), freeze_encoder=state["config"]["freeze"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for i in range(0, mel.shape[0], batch):
            x = torch.from_numpy(np.asarray(mel[i : i + batch], dtype=np.float32)).to(device)
            if gate is not None:
                from eot.augment import noise_gate

                x = noise_gate(x, gate)
            out.append(model(x).float().cpu().numpy())
    return sigmoid(np.concatenate(out))


def score_onnx(path: str, mel: np.memmap, batch: int) -> np.ndarray:
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    out = []
    for i in range(0, mel.shape[0], batch):
        x = np.asarray(mel[i : i + batch], dtype=np.float32)
        out.append(np.asarray(session.run(None, {name: x})[0]).reshape(-1))
    raw = np.concatenate(out)
    # smart-turn bakes the sigmoid into the graph; detect from the value range.
    return raw.astype(np.float64) if raw.min() >= 0 and raw.max() <= 1 else sigmoid(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", help="our .pt checkpoint")
    parser.add_argument("--onnx", help="an ONNX model taking [batch, 80, 800]")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--gate", type=float, default=None,
                        help="simulate a noise-suppressing microphone: gate frames this far below the "
                             "loudest one (normalised units, 0.75 = 30 dB; eot.augment). .pt only")
    parser.add_argument("--json", default=None)
    parser.add_argument("--save-scores", default=None,
                        help="write per-window labels/probs/utterance (.npz) for eot.stats CIs and paired tests")
    args = parser.parse_args()
    if bool(args.checkpoint) == bool(args.onnx):
        sys.exit("give exactly one of --checkpoint or --onnx")
    if args.gate is not None and args.onnx:
        sys.exit("--gate is supported for --checkpoint only")

    cache = open_cache(args.cache)
    labels = cache.labels().astype(bool)
    t0 = time.time()
    probs = (score_checkpoint(args.checkpoint, cache.mel, args.batch, args.gate) if args.checkpoint
             else score_onnx(args.onnx, cache.mel, args.batch))
    elapsed = time.time() - t0

    result = evaluate(labels, probs, groups={"language": cache.column("language"), "kind": cache.column("kind")})
    print(f"model : {args.checkpoint or args.onnx}")
    print(f"cache : {args.cache}  ({len(cache):,} windows, {elapsed:.0f}s)"
          + (f"   noise gate {args.gate:g}" if args.gate is not None else "") + "\n")
    print(HEADER)
    print("-" * len(HEADER))
    print(result.row("ALL"))
    for key, res in sorted(result.groups.items()):
        if key.startswith("language="):
            print(res.row(key.split("=", 1)[1]))
    print(f"\nthreshold@5%FN {result.threshold_at_5_fn:.3f}   ECE {result.ece:.4f}")

    if args.save_scores:
        from eot.stats import save_scores

        save_scores(args.save_scores, labels, probs, cache.column("utterance"),
                    groups={"language": cache.column("language"), "kind": cache.column("kind")},
                    model=args.checkpoint or args.onnx, data=args.cache,
                    gate="" if args.gate is None else args.gate)
        print(f"scores: {args.save_scores}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        d = asdict(result)
        d["groups"] = {k: {kk: vv for kk, vv in asdict(v).items() if kk != "groups"} for k, v in result.groups.items()}
        Path(args.json).write_text(json.dumps({"model": args.checkpoint or args.onnx, "cache": args.cache, **d}, indent=2), encoding="utf-8")
        print(f"report: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
