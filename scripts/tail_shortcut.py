#!/usr/bin/env python
"""Does the model decide from the quietness of the last 200 ms instead of the speech?

Hypothesis: in Scicom the silence after the end of a turn is appended and much
quieter than the room noise inside real pauses, so "quiet tail = end" is a
shortcut that works there and fails on real conversation (Krisp).

Two measurements per test set:

1. Correlation. AUC of a single feature computed from the last 20 log-mel frames
   (mean level and spread), with no model at all. A high value means the tail
   alone separates ends from pauses on that set. Spearman correlation between
   the model's probability and the tail level shows how much the model follows it.

2. Intervention. The last 20 frames of every window are replaced by the
   window's own quietest frame (a flat near-digital silence); nothing else
   changes. If the model reads the tail, P(end) rises for pauses and many cross
   the threshold. Reported: mean change of P for ends and for pauses, and the
   share of pauses that would be called an end at the model's calibrated
   operating threshold (threshold at 5% FN on the original windows).

Usage:
    python scripts/tail_shortcut.py --model runs/clean-seed1/best.pt
    python scripts/tail_shortcut.py --model runs/gate-aug-seed1/best.pt --json runs/tail-shortcut-gate-aug.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eot.audio import fit_window  # noqa: E402
from eot.cache import open_cache  # noqa: E402
from eot.config import SAMPLE_RATE  # noqa: E402
from eot.features import log_mel  # noqa: E402
from eot.metrics import auc_roc, fpr_at_fnr, sigmoid  # noqa: E402

TAIL = 20  # frames = 200 ms


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def load_model(path: str, device: str):
    if path.endswith(".onnx"):  # e.g. smart-turn; same [batch, 80, 800] log-mel input
        import onnxruntime as ort

        return ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    from eot.model import EotModel

    state = torch.load(path, map_location=device)
    model = EotModel(REPO_ROOT / "data" / "raw" / "whisper-tiny", freeze_encoder=state["config"]["freeze"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


def score(model, mel: np.ndarray, device: str, batch: int = 128) -> np.ndarray:
    out = []
    if not isinstance(model, torch.nn.Module):
        name = model.get_inputs()[0].name
        for i in range(0, len(mel), batch):
            out.append(np.asarray(model.run(None, {name: np.asarray(mel[i:i + batch], dtype=np.float32)})[0]).reshape(-1))
        raw = np.concatenate(out).astype(np.float64)
        return raw if raw.min() >= 0 and raw.max() <= 1 else sigmoid(raw)
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        for i in range(0, len(mel), batch):
            out.append(model(torch.from_numpy(np.asarray(mel[i:i + batch], dtype=np.float32)).to(device)).float().cpu().numpy())
    return sigmoid(np.concatenate(out))


def flatten_tail(mel: np.ndarray) -> np.ndarray:
    """Replace the last TAIL frames with the window's quietest frame."""
    m = np.array(mel, dtype=np.float32)
    energy = m.mean(axis=1)                                  # [N, T]
    quiet = m[np.arange(len(m)), :, energy.argmin(axis=1)]   # [N, 80]
    m[:, :, -TAIL:] = quiet[:, :, None]
    return m


def krisp_mel() -> tuple[np.ndarray, np.ndarray]:
    from eval_krisp import KRISP, load_rows

    wins, labels = [], []
    for a, se, y, _ in load_rows(KRISP):
        wins.append(fit_window(a[: int(round((se + 0.2) * SAMPLE_RATE))], align="right")); labels.append(y)
    mel = np.concatenate([log_mel(np.stack(wins[i:i + 64]), device="cpu").numpy() for i in range(0, len(wins), 64)])
    return mel.astype(np.float32), np.asarray(labels, dtype=bool)


def analyse(name: str, mel: np.ndarray, y: np.ndarray, model, device: str) -> dict:
    tail = np.asarray(mel[:, :, -TAIL:], dtype=np.float32)
    level, spread = tail.mean(axis=(1, 2)), tail.std(axis=(1, 2))
    a_level, a_spread = auc_roc(y, -level), auc_roc(y, -spread)
    p = score(model, mel, device)
    _, thr = fpr_at_fnr(y, p)
    p2 = score(model, flatten_tail(mel), device)
    r = {
        "set": name, "n": int(len(y)), "ends": int(y.sum()), "pauses": int((~y).sum()),
        "auc_tail_level_only": a_level, "auc_tail_spread_only": a_spread,
        "auc_model": auc_roc(y, p),
        "spearman_p_vs_quietness": spearman(p, -level),
        "threshold_5fn": thr,
        "pauses_called_end_before": float((p[~y] >= thr).mean()),
        "pauses_called_end_after_flat_tail": float((p2[~y] >= thr).mean()),
        "mean_dp_pauses": float((p2 - p)[~y].mean()), "mean_dp_ends": float((p2 - p)[y].mean()),
        "auc_model_after_flat_tail": auc_roc(y, p2),
    }
    print(f"\n=== {name}: {r['n']:,} windows ({r['ends']:,} end / {r['pauses']:,} pause)")
    print(f"  tail only (no model): AUC level {a_level:.3f}, spread {a_spread:.3f}")
    print(f"  model AUC {r['auc_model']:.3f}; Spearman(P, tail quietness) {r['spearman_p_vs_quietness']:.3f}")
    print(f"  flat silent tail: pauses called end {r['pauses_called_end_before']:.1%} -> "
          f"{r['pauses_called_end_after_flat_tail']:.1%} (threshold {thr:.3f}); mean dP pauses "
          f"{r['mean_dp_pauses']:+.3f}, ends {r['mean_dp_ends']:+.3f}; AUC after {r['auc_model_after_flat_tail']:.3f}")
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(REPO_ROOT / "runs" / "clean-seed1" / "best.pt"))
    ap.add_argument("--scicom-per-lang", type=int, default=1500, help="windows per language from scicom-test13")
    ap.add_argument("--json", default=str(REPO_ROOT / "runs" / "tail-shortcut.json"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.model, device)

    results = []
    c = open_cache(REPO_ROOT / "data" / "cache" / "scicom-test13")
    lang = c.column("language"); y_all = c.labels().astype(bool)
    rng = np.random.default_rng(0)
    for group, langs in (("scicom seen (en pl ru es zh)", ["en", "pl", "ru", "es", "zh"]),
                         ("scicom unseen w/o it (de fr pt ja ko th tr)", ["de", "fr", "pt", "ja", "ko", "th", "tr"])):
        idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(lang == L), min(args.scicom_per_lang, (lang == L).sum()),
                                                 replace=False) for L in langs]))
        results.append(analyse(group, np.asarray(c.mel[idx], dtype=np.float32), y_all[idx], model, device))
    mel, y = krisp_mel()
    results.append(analyse("krisp @0.2 s (real conversation)", mel, y, model, device))

    Path(args.json).write_text(json.dumps({"model": args.model, "results": results}, indent=2), encoding="utf-8")
    print(f"\nreport: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
