#!/usr/bin/env python
"""Fit a probability calibration on the validation caches.

The model ranks well but its probabilities are not honest: the threshold that
misses 5% of real endpoints sits at 0.007-0.03, and ECE is 0.07 on Scicom and
0.12 on Easy-Turn. Two standard post-hoc fixes are fitted on the logits:

    temperature   p = sigmoid(logit / T)          one parameter
    platt         p = sigmoid(a * logit + b)      two parameters

Both are monotone, so ranking, AUC and FP@5%FN do not change - only what the
number means. A calibrated 0.7 should be right ~70% of the time, which is what
makes a threshold readable and a confidence usable downstream. Calibration
does NOT make one threshold transfer across corpora; the per-corpus rows show
how far each corpus is from the pooled fit.

ECE in the report is out-of-fold: each cache is split in two by utterance, the
calibration is fitted on one half (pooled over caches) and scored on the
other, and vice versa. The parameters saved for deployment are then fitted on
everything.

Logits are cached in <run>/eval/logits-<name>-<cache>.npy, so re-running is
instant. Results go to <run>/calibration.json under --name, next to entries
for other variants of the same run (fp32 and int8 need separate fits: int8
shifts the scores).

Usage:
    python scripts/calibrate.py --model runs/clean-seed1/best.pt
    python scripts/calibrate.py --model runs/clean-seed1/onnx/eot-int8.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.cache import open_cache  # noqa: E402
from eot.metrics import expected_calibration_error, fpr_at_fnr, sigmoid  # noqa: E402

WHISPER = REPO_ROOT / "data" / "raw" / "whisper-tiny"
CACHE = REPO_ROOT / "data" / "cache"


# --- scoring -----------------------------------------------------------------

def logits_torch(checkpoint: Path, mel: np.memmap, batch: int) -> np.ndarray:
    """fp32 logits (no autocast: bf16 rounding would end up in the fit)."""
    from eot.model import EotModel, whisper_dir_for

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint, map_location=device)
    net = EotModel(whisper_dir_for(state), freeze_encoder=state["config"]["freeze"]).to(device)
    net.load_state_dict(state["model"])
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, mel.shape[0], batch):
            x = torch.from_numpy(np.asarray(mel[i : i + batch], dtype=np.float32)).to(device)
            out.append(net(x).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def logits_onnx(path: Path, mel: np.memmap, batch: int) -> np.ndarray:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    if "logit" not in [o.name for o in session.get_outputs()]:
        sys.exit(f"{path} has no 'logit' output - re-export it with scripts/export_onnx.py")
    out = [session.run(["logit"], {"input_features": np.asarray(mel[i : i + batch], dtype=np.float32)})[0]
           for i in range(0, mel.shape[0], batch)]
    return np.concatenate(out).reshape(-1).astype(np.float64)


def cached_logits(model: Path, name: str, cache_name: str, eval_dir: Path, batch: int) -> np.ndarray:
    path = eval_dir / f"logits-{name}-{cache_name}.npy"
    if path.exists():
        return np.load(path)
    cache = open_cache(CACHE / cache_name)
    t0 = time.time()
    print(f"scoring {cache_name} ({len(cache):,} windows) with {model.name} ...", flush=True)
    z = logits_onnx(model, cache.mel, batch) if model.suffix == ".onnx" else logits_torch(model, cache.mel, batch)
    print(f"  done in {time.time() - t0:.0f}s", flush=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, z)
    return z


# --- fitting -----------------------------------------------------------------

def fit(z: np.ndarray, y: np.ndarray, method: str) -> tuple[float, float]:
    """Minimise log-loss over (scale, bias); temperature fixes bias = 0."""
    zt = torch.from_numpy(z)
    yt = torch.from_numpy(y.astype(np.float64))
    log_a = torch.zeros(1, dtype=torch.float64, requires_grad=True)  # scale = exp(log_a) > 0
    b = torch.zeros(1, dtype=torch.float64, requires_grad=method == "platt")
    params = [log_a, b] if method == "platt" else [log_a]
    opt = torch.optim.LBFGS(params, lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(log_a.exp() * zt + b, yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_a.detach().exp()), float(b.detach())


def apply(z: np.ndarray, scale: float, bias: float) -> np.ndarray:
    return sigmoid(scale * z + bias)


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return {"ece": expected_calibration_error(y, p),
            "brier": float(np.mean((p - y) ** 2)),
            "nll": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "threshold_5fn": fpr_at_fnr(y.astype(bool), p)[1]}


def fold_of(utterances: np.ndarray) -> np.ndarray:
    """Stable 0/1 split by utterance, so one utterance never sits in both halves."""
    return np.array([hashlib.md5(u.encode()).digest()[0] & 1 for u in utterances], dtype=np.int8)


# --- main --------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help=".pt checkpoint or .onnx with a 'logit' output")
    parser.add_argument("--name", default=None, help="entry name in calibration.json "
                        "(default: 'pytorch' for .pt, the file stem for .onnx)")
    parser.add_argument("--caches", nargs="+", default=["val", "et-val2"])
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()

    model = Path(args.model)
    run = model.parent if model.suffix == ".pt" else model.parent.parent
    name = args.name or ("pytorch" if model.suffix == ".pt" else model.stem)
    eval_dir = run / "eval"

    z, y, folds, corpus = [], [], [], []
    for c in args.caches:
        cache = open_cache(CACHE / c)
        z.append(cached_logits(model, name, c, eval_dir, args.batch))
        y.append(cache.labels())
        folds.append(fold_of(cache.column("utterance")))
        corpus.append(np.full(len(cache), c))
    z, y, folds, corpus = map(np.concatenate, (z, y, folds, corpus))

    methods = ("temperature", "platt")

    # Out-of-fold calibrated probabilities: pooled fit, and per-corpus fit.
    oof = {m: np.empty_like(z) for m in methods}
    oof["platt, own corpus"] = np.empty_like(z)
    for k in (0, 1):
        tr, te = folds != k, folds == k
        for m in methods:
            a, b = fit(z[tr], y[tr], m)
            oof[m][te] = apply(z[te], a, b)
        for c in args.caches:
            a, b = fit(z[tr & (corpus == c)], y[tr & (corpus == c)], "platt")
            sel = te & (corpus == c)
            oof["platt, own corpus"][sel] = apply(z[sel], a, b)

    variants = {"raw": sigmoid(z), **oof}
    sets = {"pooled": np.ones_like(y, dtype=bool), **{c: corpus == c for c in args.caches}}

    report = {}
    print(f"\nmodel {model}   entry '{name}'   {len(y):,} windows "
          f"({', '.join(f'{c} {int((corpus == c).sum()):,}' for c in args.caches)})")
    print("out-of-fold (2 folds by utterance); FP@5%FN and AUC are unchanged by calibration\n")
    head = f"{'set':<10}{'variant':<20}{'ECE':>8}{'Brier':>8}{'NLL':>8}{'thr@5%FN':>10}"
    print(head + "\n" + "-" * len(head))
    for s, mask in sets.items():
        report[s] = {}
        for v, p in variants.items():
            if v == "platt, own corpus" and s == "pooled":
                continue
            r = scores(y[mask], p[mask])
            report[s][v] = r
            print(f"{s:<10}{v:<20}{r['ece']:>8.4f}{r['brier']:>8.4f}{r['nll']:>8.4f}{r['threshold_5fn']:>10.3f}")
        print()

    # Deployment parameters: fitted on everything.
    params = {}
    for m in methods:
        a, b = fit(z, y, m)
        p = apply(z, a, b)
        params[m] = {"scale": a, "bias": b, "threshold_5fn": fpr_at_fnr(y.astype(bool), p)[1]}
    t = 1 / params["temperature"]["scale"]
    print(f"fitted on all: temperature T = {t:.3f}   "
          f"platt a = {params['platt']['scale']:.3f}, b = {params['platt']['bias']:.3f}")
    print(f"threshold for 5% FN on pooled val, platt-calibrated: {params['platt']['threshold_5fn']:.3f}")

    out = run / "calibration.json"
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    data[name] = {
        "model": str(model),
        "apply": "p = sigmoid(scale * logit + bias)",
        "default": "platt",
        **params,
        "fit_on": args.caches,
        "windows": int(len(y)),
        "out_of_fold": report,
    }
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"saved: {out}  (entry '{name}')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
