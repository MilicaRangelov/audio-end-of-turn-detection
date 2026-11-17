#!/usr/bin/env python
"""Measure the cost of one live end-of-turn decision on this machine.

A live decision is: 8 s of raw 16 kHz audio -> log-mel (eot.features) ->
model -> probability, at batch size 1. This script times both stages for each
backend and thread count, and records what it takes to run:

    load        model load time (cold start)
    features    log-mel time, p50
    model       model time, p50
    total       features + model: p50 / p95 / p99 - the decision latency that
                adds to the 200 ms decision delay
    cpu         average CPU cores busy while deciding back to back
    RAM         peak resident memory of the process (includes torch, which
                the feature front-end needs for every backend)

Backends: torch-cpu, torch-cuda (fp32 PyTorch checkpoint), onnx-fp32,
onnx-int8 (onnxruntime, CPU). Each backend x thread count runs in its own
subprocess, so memory numbers do not leak between them. Limiting the threads
(--threads 1 2) approximates a weaker CPU: if one thread of this machine
meets the budget, a modest dual-core device likely does too - confirm by
running this script on that device.

Usage:
    python scripts/bench_latency.py
    python scripts/bench_latency.py --threads 1 2 4 0 --iters 300
    python scripts/bench_latency.py --backends onnx-int8 --threads 1
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

WHISPER = REPO_ROOT / "data" / "raw" / "whisper-tiny"
BACKENDS = ("torch-cpu", "torch-cuda", "onnx-fp32", "onnx-int8")
MARK = "@@RESULT@@"


# --- worker: one backend, one thread count -------------------------------------

def worker(args) -> dict:
    import torch

    from eot.config import SAMPLE_RATE, WINDOW_SECONDS
    from eot.features import log_mel

    proc = psutil.Process()
    rss_start = proc.memory_info().rss
    backend, threads = args.worker, args.worker_threads
    cuda = backend == "torch-cuda"
    if threads > 0:
        torch.set_num_threads(threads)

    t0 = time.perf_counter()
    if backend.startswith("torch"):
        from eot.model import EotModel, whisper_dir_for

        device = "cuda" if cuda else "cpu"
        state = torch.load(args.checkpoint, map_location=device)
        net = EotModel(whisper_dir_for(state), freeze_encoder=state["config"]["freeze"]).to(device).eval()
        net.load_state_dict(state["model"])

        def run(feats: torch.Tensor) -> float:
            with torch.no_grad():
                p = torch.sigmoid(net(feats.unsqueeze(0)))
            return float(p)  # .item() also synchronises CUDA
        model_mb = Path(args.checkpoint).stat().st_size / 1e6
    else:
        import onnxruntime as ort

        path = Path(args.onnx_dir) / f"eot-{backend.split('-')[1]}.onnx"
        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        # Spinning threads busy-wait between calls: slightly lower latency, but
        # the CPU they burn is not work, and a live detector idles between
        # decisions. Off, so "cpu" measures what the model actually needs.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

        def run(feats: torch.Tensor) -> float:
            return float(session.run(["probability"], {"input_features": feats.unsqueeze(0).numpy()})[0][0])
        model_mb = path.stat().st_size / 1e6
    load_s = time.perf_counter() - t0
    rss_loaded = proc.memory_info().rss

    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(int(SAMPLE_RATE * WINDOW_SECONDS)) * 0.1).astype(np.float32)
    feat_device = "cuda" if cuda else "cpu"

    def decide() -> tuple[float, float]:
        a = time.perf_counter()
        feats = log_mel(audio, device=feat_device)
        if cuda:
            torch.cuda.synchronize()
        b = time.perf_counter()
        run(feats)
        c = time.perf_counter()
        return (b - a) * 1000, (c - b) * 1000

    for _ in range(args.warmup):
        decide()

    feat_ms, model_ms = np.empty(args.iters), np.empty(args.iters)
    rss_peak = proc.memory_info().rss
    cpu0, wall0 = proc.cpu_times(), time.perf_counter()
    for i in range(args.iters):
        feat_ms[i], model_ms[i] = decide()
        if i % 10 == 0:
            rss_peak = max(rss_peak, proc.memory_info().rss)
    wall = time.perf_counter() - wall0
    cpu1 = proc.cpu_times()
    total = feat_ms + model_ms

    return {
        "backend": backend,
        "threads": threads,
        "load_s": load_s,
        "model_mb": model_mb,
        "features_ms": {"p50": float(np.percentile(feat_ms, 50)), "p95": float(np.percentile(feat_ms, 95))},
        "model_ms": {"p50": float(np.percentile(model_ms, 50)), "p95": float(np.percentile(model_ms, 95))},
        "total_ms": {q: float(np.percentile(total, int(q[1:]))) for q in ("p50", "p95", "p99")}
                    | {"mean": float(total.mean()), "max": float(total.max())},
        "cpu_cores_busy": ((cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)) / wall,
        "rss_mb": {"start": rss_start / 1e6, "loaded": rss_loaded / 1e6, "peak": rss_peak / 1e6},
        "gpu_mb": torch.cuda.max_memory_allocated() / 1e6 if cuda else None,
    }


# --- coordinator ---------------------------------------------------------------

def system_info() -> dict:
    info = {
        "host": platform.node(),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "cores_physical": psutil.cpu_count(logical=False),
        "cores_logical": psutil.cpu_count(logical=True),
        "cpu_max_mhz": getattr(psutil.cpu_freq(), "max", None),
        "ram_gb": psutil.virtual_memory().total / 1e9,
        "python": platform.python_version(),
    }
    try:
        import onnxruntime as ort
        import torch

        info["torch"] = torch.__version__
        info["onnxruntime"] = ort.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default=str(REPO_ROOT / "runs" / "clean-seed1" / "best.pt"))
    parser.add_argument("--onnx-dir", default=None, help="default: <checkpoint dir>/onnx")
    parser.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=BACKENDS)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 0],
                        help="intra-op threads per CPU run; 0 = library default (all cores)")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--json", default=None, help="default: runs/bench-latency-<host>.json")
    parser.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-threads", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.onnx_dir = args.onnx_dir or str(Path(args.checkpoint).parent / "onnx")

    if args.worker:
        print(MARK + json.dumps(worker(args)))
        return 0

    info = system_info()
    print(f"host  : {info['host']}  {info['cpu']}")
    print(f"cores : {info['cores_physical']} physical / {info['cores_logical']} logical, "
          f"RAM {info['ram_gb']:.0f} GB, GPU {info.get('gpu')}")
    print(f"runs  : {args.iters} decisions each after {args.warmup} warm-up, batch 1, 8 s window\n")

    jobs = []
    for b in args.backends:
        if b == "torch-cuda":
            import torch

            if torch.cuda.is_available():
                jobs.append((b, 0))
            else:
                print("torch-cuda skipped: no CUDA device")
        else:
            jobs += [(b, t) for t in args.threads]

    head = (f"{'backend':<12}{'thr':>4}{'load s':>8}{'feat':>7}{'model':>8}{'p50':>8}{'p95':>8}{'p99':>8}"
            f"{'cpu':>6}{'RAM MB':>8}{'file MB':>9}")
    print("ms per decision (feat / model = p50; p50 / p95 / p99 = total)")
    print(head + "\n" + "-" * len(head))
    results = []
    for backend, threads in jobs:
        cmd = [sys.executable, __file__, "--worker", backend, "--worker-threads", str(threads),
               "--checkpoint", args.checkpoint, "--onnx-dir", args.onnx_dir,
               "--iters", str(args.iters), "--warmup", str(args.warmup)]
        # PASSIVE: torch's OpenMP threads otherwise busy-wait after the feature
        # step and show up as ~1 extra core of "work" (2.9 vs 1.9 cores at
        # 2 threads); latency is the same either way.
        env = dict(os.environ, PYTHONWARNINGS="ignore", OMP_WAIT_POLICY="PASSIVE")
        out = subprocess.run(cmd, capture_output=True, text=True, env=env)
        line = next((l for l in out.stdout.splitlines() if l.startswith(MARK)), None)
        if out.returncode != 0 or line is None:
            print(f"{backend:<12}{threads:>4}  FAILED\n{out.stderr[-2000:]}")
            continue
        r = json.loads(line[len(MARK):])
        results.append(r)
        t = r["total_ms"]
        thr = "gpu" if backend == "torch-cuda" else (str(threads) if threads else "all")
        print(f"{backend:<12}{thr:>4}{r['load_s']:>8.1f}{r['features_ms']['p50']:>7.1f}{r['model_ms']['p50']:>8.1f}"
              f"{t['p50']:>8.1f}{t['p95']:>8.1f}{t['p99']:>8.1f}{r['cpu_cores_busy']:>6.1f}"
              f"{r['rss_mb']['peak']:>8.0f}{r['model_mb']:>9.1f}", flush=True)

    out_path = Path(args.json or REPO_ROOT / "runs" / f"bench-latency-{info['host']}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"system": info, "iters": args.iters, "results": results}, indent=2),
                        encoding="utf-8")
    print(f"\nreport: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
