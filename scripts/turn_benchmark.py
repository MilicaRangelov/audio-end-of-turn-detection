#!/usr/bin/env python
"""Voice-bot test pipeline: whole recorded turns through each endpointing rule.

Each Scicom row is one complete turn with exact timestamps: the pauses inside it
(the speaker went on) and the final silence (the speaker had finished). This
replays every sampled turn through the live system - the same Silero VAD
logic as the bot (eot.runtime.TurnDetector) and the same current-turn model
window - and asks what a voice bot would have done:

    cut-in          the bot answered in a pause INSIDE the turn
    response delay  for turns not cut: decision time - true end of speech

Rules simulated (model scores are computed once and cached, so the sweeps
are free):
    silence T       classic bot: answer after T s of silence, T = 0.2 .. 2.0
    single          one model check at 0.2 s, any threshold, fallback 1.5 s
    staged          check at 0.2 s (t1) then 0.5 s (t2), fallback 1.0 / 1.5 s;
                    a grid of (t1, t2), reported as its best-trade-off front

Outputs in runs/benchmark/<name>/:
    turns.json      per turn: VAD pauses, interior/terminal, model scores
    curves.csv      every rule x setting: cut-in rate, delay median / mean / p90
    figure.svg      response delay vs cut-in rate per model, silence rule as baseline
and a table of the named operating points plus "best cut-in rate at the same
delay as silence T".

--gate-db simulates a noise-suppressing microphone: every 10 ms frame more
than that many dB below the loudest frame of the turn is set to zero, before
VAD and models.

Validation is for choosing settings; run --split test once, at the end, for
the numbers that go in the thesis.

Usage:
    python scripts/turn_benchmark.py --name val --models current gate-aug smart-turn
    python scripts/turn_benchmark.py --name val-gate30 --gate-db 30 --models current gate-aug smart-turn
    python scripts/turn_benchmark.py --name krisp --corpus krisp --models current gate-aug smart-turn
    python scripts/turn_benchmark.py --name val --report-only
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.audio import decode  # noqa: E402
from eot.config import SAMPLE_RATE  # noqa: E402
from eot.registry import find  # noqa: E402
from eot.windows import derive_windows, timestamp_offset  # noqa: E402

RAW = REPO_ROOT / "data" / "raw"
OUT = REPO_ROOT / "runs" / "benchmark"
TAIL_S = 2.2          # silence after the true end, so every rule can decide
CHECKS = (0.2, 0.5)   # pause offsets at which model scores are stored
SINGLE_FALLBACK = 1.5
KRISP = RAW / "krisp-ood" / "data" / "test.parquet"


# --------------------------------------------------------------------------- turns


def sample_krisp(limit: int | None, seed: int) -> list[dict]:
    """Krisp turn-taking test: every clip is one speaker up to one pause of known length.

    hold  = the speaker went on after the pause (the clip ends where they resume),
    shift = they had finished. None of the models was trained on Krisp.
    """
    t = pq.read_table(KRISP, columns=["duration", "last_silence_duration", "label"])
    rows = [{"id": f"krisp_{i}", "lang": "en", "file": str(KRISP), "row": i, "duration": float(d),
             "silence": float(s), "label": lab}
            for i, (d, s, lab) in enumerate(zip(t.column("duration").to_pylist(),
                                                t.column("last_silence_duration").to_pylist(),
                                                t.column("label").to_pylist()))]
    if limit and limit < len(rows):  # the file is ordered by label: sample, never truncate
        rows = random.Random(seed).sample(rows, limit)
    return rows


def sample_turns(split: str, languages: list[str], per_lang: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    picked = []
    for lang in languages:
        files = sorted((RAW / f"scicom-{lang}" / "data" / split).glob("*.parquet"))
        rows = []
        for path in files:
            t = pq.read_table(path, columns=["id", "duration", "silence_spans"])
            for i, (uid, dur, sp) in enumerate(zip(t.column("id").to_pylist(), t.column("duration").to_pylist(),
                                                   t.column("silence_spans").to_pylist())):
                ws = derive_windows(sp or [], dur, 0.0)
                if any(w.label == 1 for w in ws):  # valid terminal silence, >= 0.3 s of speech
                    rows.append({"id": uid, "lang": lang, "file": str(path), "row": i, "duration": dur,
                                 "last_start": float(sp[-1]["start"])})
        picked += rng.sample(rows, min(per_lang, len(rows)))
    return picked


def load_audio(turns: list[dict]) -> dict[str, np.ndarray]:
    """Decoded audio per turn id, plus the timestamp offset stored on the turn."""
    out = {}
    by_file: dict[str, list[dict]] = {}
    for t in turns:
        by_file.setdefault(t["file"], []).append(t)
    for path, ts in by_file.items():
        table = pq.read_table(path, columns=["audio"]).take(pa.array([t["row"] for t in ts]))
        for t, a in zip(ts, table.column("audio").to_pylist()):
            audio = decode(a["bytes"])
            if "label" in t:  # Krisp: speech ends `silence` before the end of the clip
                t["true_end"] = audio.shape[0] / SAMPLE_RATE - t["silence"]
            else:             # Scicom: corpus timestamps, shifted by the MP3 priming offset
                t["offset"] = timestamp_offset(audio.shape[0], t["duration"])
                t["true_end"] = t["last_start"] + t["offset"]
            out[t["id"]] = audio
    return out


def frame_rms(audio: np.ndarray, hop: int = 160) -> np.ndarray:
    k = audio.size // hop
    return np.sqrt((audio[: k * hop].reshape(k, hop).astype(np.float64) ** 2).mean(axis=1))


def prepare(audio: np.ndarray, turn: dict, gate_db: float | None, rng: np.random.Generator) -> np.ndarray:
    """Append silence (noise at the clip's own floor) after the true end; optional mic gate.

    A Krisp hold clip gets no tail: its pause ends where the clip ends, because
    that is where the speaker resumed.
    """
    have = audio.size / SAMPLE_RATE - turn["true_end"]
    floor = max(float(np.percentile(frame_rms(audio), 10)), 1e-5) if audio.size >= 1600 else 1e-4
    need = 0.0 if turn.get("label") == "hold" else max(0.0, TAIL_S - have)
    x = np.concatenate([audio, rng.normal(0.0, floor, int(need * SAMPLE_RATE)).astype(np.float32)])
    if gate_db is not None:
        rms = frame_rms(x)
        keep = rms >= rms.max() * 10 ** (-gate_db / 20)
        mask = np.repeat(keep, 160)
        x = x.copy()
        x[: mask.size][~mask] = 0.0
        x[mask.size:] = 0.0
    return x


def vad_pauses(audio: np.ndarray, continues: bool = False) -> tuple[float | None, list[dict]]:
    """Run the bot's own VAD logic; returns (turn start, pauses [{start, len, interior}]).

    continues=True: the speaker goes on after the audio ends (Krisp hold), so the
    last pause is inside the turn too.
    """
    from eot.runtime import TurnDetector

    det = TurnDetector(None, endpoint="silence", silence_s=1e6)  # never decides: VAD events only
    events = []
    step = SAMPLE_RATE // 2  # < the 10 s buffer, so no frame is ever trimmed away
    for i in range(0, audio.size, step):
        events += det.push(audio[i : i + step])
    starts = [e.t for e in events if e.type in ("speech_start", "resume")]
    ends = [e.t for e in events if e.type == "speech_end"]
    if not starts:
        return None, []
    total = audio.size / SAMPLE_RATE
    pauses = []
    for end in ends:
        nxt = next((s for s in starts if s > end), None)
        pauses.append({"start": end, "len": (nxt - end) if nxt is not None else total - end,
                       "interior": nxt is not None or continues})
    return starts[0], pauses


# --------------------------------------------------------------------------- scoring


class Scorer:
    """Calibrated P for one model, with the runtime's window convention."""

    def __init__(self, key: str, device: str):
        from eot.runtime import EotScorer

        self.entry = find(key)
        self.net = EotScorer(self.entry.file, device=device if self.entry.file.suffix == ".pt" else "cpu",
                             threshold=None if self.entry.calibrated else 0.5)
        self.pre = self.net.pre_roll_s

    def __call__(self, audio: np.ndarray, turn_start: float, t: float) -> float:
        lo = max(0, int((turn_start - self.pre) * SAMPLE_RATE))
        return self.net(audio[lo : int(t * SAMPLE_RATE)])[0]


def score_turns(turns, audio, models, device, gate_db, seed):
    rng = np.random.default_rng(seed)
    scorers = {}
    t0 = time.time()
    for k, t in enumerate(turns, 1):
        if "pauses" in t:
            missing = [m for m in models if any(m not in p["P"] for p in t["pauses"] if p["len"] >= CHECKS[0])]
            if not missing:
                continue
        x = prepare(audio[t["id"]], t, gate_db, rng)
        if "pauses" not in t:
            t["turn_start"], t["pauses"] = vad_pauses(x, continues=t.get("label") == "hold")
            for p in t["pauses"]:
                p["P"] = {}
            missing = models
        if t["turn_start"] is None:
            continue
        for m in missing:
            if m not in scorers:
                scorers[m] = Scorer(m, device)
            for p in t["pauses"]:
                p["P"][m] = {str(c): scorers[m](x, t["turn_start"], p["start"] + c) for c in CHECKS if p["len"] >= c}
        if k % 100 == 0:
            print(f"  {k:,}/{len(turns):,} turns  ({time.time() - t0:.0f}s)", flush=True)


# --------------------------------------------------------------------------- rules


def simulate(turn: dict, rule: tuple, model: str | None) -> tuple[str, float]:
    """('cut', t) | ('end', delay) | ('none', nan) for one turn under one rule."""
    kind = rule[0]
    for p in turn["pauses"]:
        L, P = p["len"], p["P"].get(model, {}) if model else {}
        t = None
        if kind == "silence":
            if L >= rule[1]:
                t = p["start"] + rule[1]
        elif kind == "single":
            thr = rule[1]
            if L >= 0.2 and P.get("0.2", 0.0) >= thr:
                t = p["start"] + 0.2
            elif L >= SINGLE_FALLBACK:
                t = p["start"] + SINGLE_FALLBACK
        else:  # staged
            t1, t2, fb = rule[1], rule[2], rule[3]
            if L >= 0.2 and P.get("0.2", 0.0) >= t1:
                t = p["start"] + 0.2
            elif L >= 0.5 and P.get("0.5", 0.0) >= t2:
                t = p["start"] + 0.5
            elif L >= fb:
                t = p["start"] + fb
        if t is not None:
            return ("cut", t) if p["interior"] else ("end", t - turn["true_end"])
    return "none", math.nan


def metrics(turns: list[dict], rule: tuple, model: str | None) -> dict:
    outs = [simulate(t, rule, model) for t in turns]
    n = len(outs)
    cut = sum(o == "cut" for o, _ in outs)
    d = np.array([v for o, v in outs if o == "end"])
    holds = [o for t, (o, _) in zip(turns, outs) if t.get("label") == "hold"]
    extra = {"hold_cut_rate": sum(o == "cut" for o in holds) / len(holds)} if holds else {}
    return {"turns": n, "cut_rate": cut / max(n, 1), **extra,
            "delay_median": float(np.median(d)) if d.size else math.nan,
            "delay_mean": float(d.mean()) if d.size else math.nan,
            "delay_p90": float(np.percentile(d, 90)) if d.size else math.nan}


def rules_for(model: str | None):
    if model is None:
        return [("silence", round(T, 2)) for T in np.arange(0.2, 2.01, 0.1)]
    single = [("single", round(x, 3)) for x in np.r_[np.arange(0.02, 0.1, 0.02), np.arange(0.1, 0.99, 0.05)]]
    staged = [("staged", round(a, 2), round(b, 2), fb) for a in np.arange(0.4, 0.96, 0.05)
              for b in np.arange(0.1, 0.81, 0.05) if b <= a for fb in (1.0, 1.5)]
    return single + staged


def front(rows: list[dict], key: str = "cut_rate", delay: str = "delay_median") -> list[dict]:
    """Best trade-off: no other setting is both faster and cuts in less."""
    rows = sorted(rows, key=lambda r: (r[delay], r[key]))
    out, best = [], 1.1
    for r in rows:
        if r[key] < best - 1e-9:
            out.append(r)
            best = r[key]
    return out


# --------------------------------------------------------------------------- report


def svg(curves: dict[str, list[dict]], points: list[tuple], path: Path, key: str = "cut_rate",
        ylabel: str = "turns cut in (%)") -> None:
    W, H, L, B, T, R = 760, 480, 70, 60, 30, 190
    xmax = 1.6
    ymax = max(5.0, min(100.0, max(r[key] * 100 for c in curves.values() for r in c) * 1.1))
    X = lambda v: L + v / xmax * (W - L - R)  # noqa: E731
    Y = lambda v: H - B - v / ymax * (H - B - T)  # noqa: E731
    palette = ["#2a7ab0", "#d1495b", "#3c9d5d", "#8a5fbf", "#e08a00", "#555555"]
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Segoe UI, Arial" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>']
    for v in np.arange(0, xmax + 1e-9, 0.2):
        s.append(f'<line x1="{X(v):.1f}" y1="{T}" x2="{X(v):.1f}" y2="{H - B}" stroke="#eee"/>'
                 f'<text x="{X(v):.1f}" y="{H - B + 16}" text-anchor="middle" fill="#666">{v:.1f}</text>')
    step = 5 if ymax <= 40 else 10
    for v in np.arange(0, ymax + 1e-9, step):
        s.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}" stroke="#eee"/>'
                 f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#666">{v:.0f}%</text>')
    s.append(f'<text x="{(L + W - R) / 2}" y="{H - 18}" text-anchor="middle">median response delay after the speaker finished (s)</text>')
    s.append(f'<text x="18" y="{(T + H - B) / 2}" text-anchor="middle" transform="rotate(-90 18 {(T + H - B) / 2})">{ylabel}</text>')
    for k, (name, rows) in enumerate(curves.items()):
        col = "#888888" if name.startswith("silence") else palette[k % len(palette)]
        pts = [(X(r["delay_median"]), Y(r[key] * 100)) for r in rows
               if not math.isnan(r["delay_median"]) and r["delay_median"] <= xmax]
        if len(pts) > 1:
            dash = ' stroke-dasharray="6 4"' if name.startswith("silence") else ""
            s.append(f'<polyline fill="none" stroke="{col}" stroke-width="2"{dash} points="'
                     + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')
        ly = T + 18 + k * 20
        s.append(f'<line x1="{W - R + 14}" y1="{ly - 4}" x2="{W - R + 38}" y2="{ly - 4}" stroke="{col}" stroke-width="2"/>'
                 f'<text x="{W - R + 44}" y="{ly}">{name}</text>')
    for label, r in points:
        if math.isnan(r["delay_median"]) or r["delay_median"] > xmax:
            continue
        x, y = X(r["delay_median"]), Y(r[key] * 100)
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="black"/>'
                 f'<text x="{x + 6:.1f}" y="{y - 6:.1f}" font-size="11">{label}</text>')
    s.append("</svg>")
    path.write_text("\n".join(s), encoding="utf-8")


def report(turns: list[dict], models: list[str], out: Path, deployed: dict[str, float]) -> None:
    turns = [t for t in turns if t.get("turn_start") is not None]
    n_int = sum(p["interior"] for t in turns for p in t["pauses"])
    krisp = any("label" in t for t in turns)
    # Krisp: the cut-in rate that matters is over the hold pauses (the speaker went on)
    ck = "hold_cut_rate" if krisp else "cut_rate"
    what = "hold pauses cut in" if krisp else "turns cut in"
    if krisp:
        nh = sum(t["label"] == "hold" for t in turns)
        print(f"\n{len(turns):,} Krisp clips: {nh:,} hold / {len(turns) - nh:,} shift, "
              f"{n_int:,} pauses where the speaker went on (VAD)\n")
    else:
        print(f"\n{len(turns):,} turns, {n_int:,} pauses inside turns (VAD), "
              f"languages {sorted({t['lang'] for t in turns})}\n")
    rows = []
    sil = [dict(model="-", rule="silence", setting=f"{r[1]:g}", **metrics(turns, r, None)) for r in rules_for(None)]
    rows += sil
    curves = {"silence T (classic)": sil}
    points = []
    for m in models:
        mr = []
        for r in rules_for(m):
            setting = f"{r[1]:g}" if r[0] == "single" else f"{r[1]:g}/{r[2]:g} fb{r[3]:g}"
            mr.append(dict(model=m, rule=r[0], setting=setting, **metrics(turns, r, m)))
        rows += mr
        curves[f"{m} staged"] = front([r for r in mr if r["rule"] == "staged"], ck)
    with open(out / "curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def pick(model, rule, setting):
        return next(r for r in rows if r["model"] == model and r["rule"] == rule and r["setting"] == setting)

    named = [("silence 0.5 s", pick("-", "silence", "0.5")), ("silence 0.7 s", pick("-", "silence", "0.7")),
             ("silence 1.0 s", pick("-", "silence", "1"))]
    for m in models:
        if m in deployed:
            thr = min((float(r["setting"]) for r in rows if r["model"] == m and r["rule"] == "single"),
                      key=lambda v: abs(v - deployed[m]))
            named.append((f"{m} single @{thr:g}", pick(m, "single", f"{thr:g}")))
        if m == "smart-turn":
            named.append(("smart-turn single @0.5", pick(m, "single", "0.5")))
        for st in ("0.6/0.3 fb1", "0.75/0.5 fb1"):
            named.append((f"{m} staged {st}", pick(m, "staged", st)))
    print(f"{'setting':<34}{'cut-in %':>9}{'delay med':>11}{'mean':>8}{'p90':>8}"
          + ("   (cut-in % = of hold pauses)" if krisp else ""))
    print("-" * 70)
    for label, r in named:
        print(f"{label:<34}{r[ck] * 100:>8.1f}%{r['delay_median']:>10.2f}s{r['delay_mean']:>7.2f}s"
              f"{r['delay_p90']:>7.2f}s")
        if label.startswith("silence") or "staged 0.6" in label:
            points.append((label.replace(" staged", ""), r))

    # Matched on the MEAN delay: a staged rule can hide a slow fallback tail behind a fast median.
    print("\nAt the same MEAN delay as the classic rule - lowest cut-in rate any staged setting reaches")
    print("(setting: t1 at 0.2 s / t2 at 0.5 s, fallback; with its median and p90 delay):\n")
    for T in ("0.5", "0.7", "1"):
        s = pick("-", "silence", T)
        print(f"  silence {T:<4} {s[ck] * 100:>5.1f}%   mean {s['delay_mean']:.2f}  median {s['delay_median']:.2f}"
              f"  p90 {s['delay_p90']:.2f}")
        for m in models:
            ok = [r for r in rows if r["model"] == m and r["rule"] == "staged" and r["delay_mean"] <= s["delay_mean"] + 1e-9]
            if not ok:
                print(f"    {m:<14} -")
                continue
            b = min(ok, key=lambda r: r[ck])
            print(f"    {m:<14} {b[ck] * 100:>5.1f}%   mean {b['delay_mean']:.2f}  median {b['delay_median']:.2f}"
                  f"  p90 {b['delay_p90']:.2f}   ({b['setting']})")

    svg(curves, points, out / "figure.svg", ck, f"{what} (%)")
    print(f"\ncurves: {out / 'curves.csv'}\nfigure: {out / 'figure.svg'}")


# --------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="output folder under runs/benchmark/")
    parser.add_argument("--corpus", choices=["scicom", "krisp"], default="scicom",
                        help="krisp: English conversation none of the models was trained on")
    parser.add_argument("--limit", type=int, default=None, help="krisp: random subset of clips (default all)")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--languages", nargs="+", default=["en", "es", "pl", "ru", "zh"])
    parser.add_argument("--per-lang", type=int, default=300)
    parser.add_argument("--models", nargs="+", default=["current", "gate-aug", "smart-turn"],
                        help="registry keys (python scripts/calibrate_all.py --list)")
    parser.add_argument("--gate-db", type=float, default=None, help="simulate a noise-suppressing mic")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "turns.json"
    if args.corpus == "krisp":
        settings = {"corpus": "krisp", "limit": args.limit, "gate_db": args.gate_db, "seed": args.seed}
    else:  # unchanged keys, so earlier Scicom runs stay readable
        settings = {"split": args.split, "languages": args.languages, "per_lang": args.per_lang,
                    "gate_db": args.gate_db, "seed": args.seed}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["settings"] != settings:
            sys.exit(f"{out} was built with {state['settings']} - use another --name")
        turns = state["turns"]
    else:
        if args.corpus == "krisp":
            print(f"reading Krisp clips{f' ({args.limit} sampled)' if args.limit else ''} ...", flush=True)
            turns = sample_krisp(args.limit, args.seed)
        else:
            print(f"sampling {args.per_lang} turns per language from Scicom {args.split} ...", flush=True)
            turns = sample_turns(args.split, args.languages, args.per_lang, args.seed)

    if not args.report_only:
        need = [t for t in turns if "pauses" not in t
                or any(m not in p["P"] for m in args.models for p in t["pauses"] if p["len"] >= CHECKS[0])]
        if need:
            print(f"decoding {len(need):,} turns ...", flush=True)
            audio = load_audio(need)
            print(f"VAD + scoring ({', '.join(args.models)}) ...", flush=True)
            score_turns(need, audio, args.models, args.device, args.gate_db, args.seed)
            state_path.write_text(json.dumps({"settings": settings, "turns": turns}), encoding="utf-8")

    deployed = {}
    for m in args.models:
        e = find(m)
        if not e.reference:
            from eot.runtime import EotScorer

            deployed[m] = EotScorer._calibration(type("S", (), {"path": e.file, "onnx": e.file.suffix == ".onnx"})(),
                                                 None)[2]
    report(turns, args.models, out, deployed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
