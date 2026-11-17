#!/usr/bin/env python
"""Compare the model against the fixed-silence-threshold baseline on Krisp OOD.

Krisp is the only corpus here that makes this comparison honest: real English
conversation, human-labelled shift/hold, and it ships `last_silence_duration` -
exactly the quantity a VAD-plus-fixed-threshold endpointer decides on. Speech
ends at `duration - last_silence_duration`, so a window can be cut at any
decision latency.

Three numbers are reported, and they must not be conflated:

  1. Baseline, latency unconstrained. "Declare shift once silence exceeds T",
     sweeping T. Genuinely discriminative, because people do pause longer at
     turn ends - but reaching its better operating points costs over a second
     of waiting.

  2. Baseline at a fixed latency D. All the observer knows at that moment is
     whether the silence has reached D. For small D that is true of nearly every
     clip, so it carries almost no information and its AUC sits near 0.5. This
     is the baseline a real-time system actually has at D.

  3. The model at the same fixed latency D, with the window cut at speech end
     plus D. The fixed cut deliberately withholds silence duration, so the model
     must decide from the speech itself.

Comparing 3 against 2 is the like-for-like comparison at equal latency.
Comparing 3 against 1 shows what the latency constraint costs. An earlier
version of this script matched the two systems on false-positive rate alone and
reported "latency saved"; that flattered the model by ignoring its much higher
miss rate, and has been removed.

Usage:
    python scripts/eval_krisp.py --checkpoint runs/<run>/best.pt
    python scripts/eval_krisp.py --checkpoint runs/<run>/best.pt --delays 0.0 0.2 0.4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.audio import decode, fit_window  # noqa: E402
from eot.config import SAMPLE_RATE  # noqa: E402
from eot.features import log_mel  # noqa: E402
from eot.metrics import HEADER, evaluate, sigmoid  # noqa: E402

KRISP = REPO_ROOT / "data" / "raw" / "krisp-ood" / "data" / "test.parquet"
WHISPER = REPO_ROOT / "data" / "raw" / "whisper-tiny"
COLUMNS = ["audio", "duration", "last_silence_duration", "label", "speaker_id", "gender"]


def load_rows(path: Path):
    """Yield (audio float32, speech_end_s, label bool, meta) per clip.

    The file is ordered by label, so never truncate here - subsample afterwards.
    """
    parquet = pq.ParquetFile(path)
    for rg in range(parquet.num_row_groups):
        table = parquet.read_row_group(rg, columns=COLUMNS)
        audios = table.column("audio").to_pylist()
        durs = table.column("duration").to_pylist()
        sils = table.column("last_silence_duration").to_pylist()
        labels = table.column("label").to_pylist()
        speakers = table.column("speaker_id").to_pylist()
        genders = table.column("gender").to_pylist()
        for blob, dur, sil, label, spk, gen in zip(audios, durs, sils, labels, speakers, genders):
            audio = decode(blob["bytes"])
            # Trust the decoded length over `duration`; silence length is metadata.
            speech_end = audio.shape[0] / SAMPLE_RATE - float(sil)
            yield audio, speech_end, label == "shift", {
                "silence": float(sil), "speaker": spk, "gender": gen, "duration": float(dur)
            }


def score_model(checkpoint: str, windows: np.ndarray, device: str, batch: int) -> np.ndarray:
    if checkpoint.endswith(".onnx"):  # e.g. smart-turn: same windows, same log-mel front end
        import onnxruntime as ort

        session = ort.InferenceSession(checkpoint, providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        out = []
        for i in range(0, windows.shape[0], batch):
            mel = log_mel(windows[i : i + batch], device="cpu").numpy().astype(np.float32)
            out.append(np.asarray(session.run(None, {name: mel})[0]).reshape(-1))
        raw = np.concatenate(out).astype(np.float64)
        return raw if raw.min() >= 0 and raw.max() <= 1 else sigmoid(raw)
    import torch

    from eot.model import EotModel, whisper_dir_for

    state = torch.load(checkpoint, map_location=device)
    model = EotModel(whisper_dir_for(state), freeze_encoder=state["config"]["freeze"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, windows.shape[0], batch):
            mel = log_mel(windows[i : i + batch], device=device)
            out.append(model(mel).float().cpu().numpy())
    return sigmoid(np.concatenate(out))


def operating_point(predicted: np.ndarray, labels: np.ndarray) -> dict:
    tp = int((predicted & labels).sum())
    fp = int((predicted & ~labels).sum())
    fn = int((~predicted & labels).sum())
    tn = int((~predicted & ~labels).sum())
    fpr = fp / max(fp + tn, 1)
    tpr = tp / max(tp + fn, 1)
    return {
        "fpr": fpr,
        "fnr": 1.0 - tpr,
        "accuracy": (tp + tn) / max(labels.size, 1),
        "youden_j": tpr - fpr,  # balanced quality, prior-independent
    }


def baseline_sweep(silence: np.ndarray, labels: np.ndarray) -> list[dict]:
    """'Declare shift once silence exceeds T', over candidate wait times T."""
    rows = []
    for t in np.arange(0.05, 3.01, 0.05):
        row = {"threshold_s": round(float(t), 3)}
        row.update(operating_point(silence >= t, labels))
        rows.append(row)
    return rows


def best_j_for_scores(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Best Youden's J over every threshold of a continuous score."""
    best = {"youden_j": -np.inf}
    for t in np.unique(np.quantile(scores, np.linspace(0, 1, 201))):
        point = operating_point(scores >= t, labels)
        if point["youden_j"] > best["youden_j"]:
            best = {"threshold": float(t), **point}
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help=".pt checkpoint or .onnx model taking [batch, 80, 800]")
    parser.add_argument("--delays", type=float, nargs="+", default=[0.2],
                        help="decision latencies to evaluate at")
    parser.add_argument("--data", default=str(KRISP))
    parser.add_argument("--device", default="cpu", help="cpu keeps the GPU free for training")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None, help="random subsample, for a quick check")
    parser.add_argument("--json", default=str(REPO_ROOT / "runs" / "krisp-baseline.json"))
    parser.add_argument("--save-scores", default=None,
                        help="per-clip labels/probs (.npz, clustered by speaker) for eot.stats; with several "
                             "delays the delay is appended to the file name")
    parser.add_argument("--reached", action="store_true",
                        help="at each delay keep only clips whose trailing silence is at least that long: the "
                             "check would really happen (a later check in a staged rule). Without it, clips with "
                             "less silence are cut at the clip end")
    args = parser.parse_args()

    t0 = time.time()
    print(f"reading {args.data}")
    audio, speech_end, labels, meta = [], [], [], []
    for a, se, y, m in load_rows(Path(args.data)):
        audio.append(a)
        speech_end.append(se)
        labels.append(y)
        meta.append(m)
    if args.limit and args.limit < len(audio):
        keep = np.random.default_rng(0).choice(len(audio), args.limit, replace=False)
        audio = [audio[i] for i in keep]
        speech_end = [speech_end[i] for i in keep]
        labels = [labels[i] for i in keep]
        meta = [meta[i] for i in keep]

    labels = np.asarray(labels, dtype=bool)
    silence = np.asarray([m["silence"] for m in meta])
    genders = np.asarray([m["gender"] for m in meta])
    print(f"{labels.size:,} clips: {int(labels.sum()):,} shift / {int((~labels).sum()):,} hold "
          f"({time.time() - t0:.0f}s)")
    print(f"trailing silence: shift median {np.median(silence[labels]):.2f}s  "
          f"hold median {np.median(silence[~labels]):.2f}s")

    report: dict = {"clips": int(labels.size), "checkpoint": args.checkpoint}

    # --- 1. baseline with no latency limit --------------------------------------
    print("\n=== 1. BASELINE, latency unconstrained (threshold on silence length) ===")
    sweep = baseline_sweep(silence, labels)
    base = evaluate(labels, silence / max(silence.max(), 1e-9))
    best_base = max(sweep, key=lambda r: r["youden_j"])
    print(f"AUC-ROC {base.auc_roc:.4f}   AUC-PR {base.auc_pr:.4f}")
    print(f"best operating point: T={best_base['threshold_s']:.2f}s  "
          f"FPR {best_base['fpr'] * 100:.1f}%  FNR {best_base['fnr'] * 100:.1f}%  "
          f"acc {best_base['accuracy'] * 100:.1f}%  J={best_base['youden_j']:.3f}")
    print(f"\n{'wait T':>8}{'FPR %':>9}{'FNR %':>9}{'acc %':>9}{'J':>8}")
    for row in sweep:
        if abs(row["threshold_s"] * 100 % 25) < 1e-6:
            print(f"{row['threshold_s']:>8.2f}{row['fpr'] * 100:>9.2f}{row['fnr'] * 100:>9.2f}"
                  f"{row['accuracy'] * 100:>9.2f}{row['youden_j']:>8.3f}")
    report["baseline_unconstrained"] = {
        "auc_roc": base.auc_roc, "auc_pr": base.auc_pr, "best": best_base, "sweep": sweep,
    }

    # --- 2 and 3. equal-latency comparison -------------------------------------
    print("\n=== 2 vs 3. EQUAL LATENCY: what each system can do at the same instant ===")
    print(HEADER)
    print("-" * len(HEADER))
    report["by_delay"] = {}
    all_labels, all_genders = labels, genders
    for delay in args.delays:
        sel = (silence >= delay - 1e-6) if args.reached else np.ones(len(audio), dtype=bool)
        labels, genders = all_labels[sel], all_genders[sel]
        if args.reached:
            print(f"reached {delay:.2f}s: {int(sel.sum()):,} clips ({int(labels.sum()):,} shift / "
                  f"{int((~labels).sum()):,} hold)")
        # 2. the baseline's entire knowledge at time `delay` is one near-constant bit
        base_at_d_scores = (silence[sel] >= delay).astype(np.float64)
        base_at_d = evaluate(labels, base_at_d_scores)
        print(base_at_d.row(f"baseline @ {delay:.2f}s"))

        # 3. the model, window cut at speech end + delay
        windows = np.stack([
            fit_window(a[: int(round((se + delay) * SAMPLE_RATE))], align="right")
            for a, se, keep in zip(audio, speech_end, sel) if keep
        ])
        probs = score_model(args.checkpoint, windows, args.device, args.batch)
        result = evaluate(labels, probs, groups={"gender": genders})
        if args.save_scores:
            from eot.stats import save_scores

            out_scores = Path(args.save_scores)
            if len(args.delays) > 1:
                out_scores = out_scores.with_name(f"{out_scores.stem}-{delay:.2f}{out_scores.suffix}")
            save_scores(out_scores, labels, probs, [m["speaker"] for m, keep in zip(meta, sel) if keep],
                        groups={"gender": genders}, model=args.checkpoint, data=args.data, delay=delay)
            print(f"    scores: {out_scores}")
        print(result.row(f"model    @ {delay:.2f}s"))

        best_model = best_j_for_scores(probs, labels)
        print(f"    model best J {best_model['youden_j']:.3f} "
              f"(FPR {best_model['fpr'] * 100:.1f}%, FNR {best_model['fnr'] * 100:.1f}%)"
              f"   vs unconstrained baseline best J {best_base['youden_j']:.3f}"
              f" at T={best_base['threshold_s']:.2f}s")
        print()

        report["by_delay"][f"{delay:.2f}"] = {
            "clips": int(sel.sum()), "reached_only": bool(args.reached),
            "baseline_at_latency": {"auc_roc": base_at_d.auc_roc, "fpr": base_at_d.fpr,
                                    "fnr": base_at_d.fnr, "accuracy": base_at_d.accuracy},
            "model": {"auc_roc": result.auc_roc, "auc_pr": result.auc_pr,
                      "accuracy": result.accuracy, "fpr": result.fpr, "fnr": result.fnr,
                      "fp_at_5_fn": result.fp_at_5_fn, "ece": result.ece,
                      "best_j": best_model},
        }

    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {out}   ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
