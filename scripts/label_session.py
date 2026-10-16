#!/usr/bin/env python
"""Label the decisions of recorded live sessions afterwards, then score them.

Pressing a key live is easy to forget and leaves under a second to judge. This
plays each decision back - the CONTEXT seconds before it, a short beep at the
decision instant, then the AFTER seconds that followed (so you hear whether you
went on talking) - and asks whether the decision was right.

Keys:  r = right   w = wrong   u = unsure (excluded)   a = play again
       s = skip for now   q = save and quit

Labels go to <session>/labels.json and are resumed on the next run. Live `w`
marks are shown as a hint; --trust-live-marks takes a session's live marks as
its labels (marked = wrong, unmarked = right) without asking.

Every labelled model call also gives the truth for that pause:
    end_of_turn right / hold wrong   -> the user had finished
    end_of_turn wrong / hold right   -> the user had not finished
so --report also shows AUC and the cut-in / late rates at other thresholds,
on the speaker's own voice.

Usage:
    python scripts/label_session.py                       # all sessions in runs/live
    python scripts/label_session.py runs/live/20261016-193553 --language sr
    python scripts/label_session.py --report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eot.audio import decode  # noqa: E402
from eot.config import SAMPLE_RATE  # noqa: E402
from eot.metrics import auc_roc  # noqa: E402

DECISIONS = ("hold", "end_of_turn", "barge_in", "backchannel")
LIVE = REPO_ROOT / "runs" / "live"


def load(session: Path):
    events = [json.loads(l) for l in (session / "events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    path = session / "labels.json"
    labels = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"language": None, "labels": {}}
    return events, labels


def save(session: Path, labels: dict) -> None:
    (session / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")


def describe(e: dict) -> str:
    what = {"end_of_turn": "ENDED your turn", "hold": "WAITED (you are not finished)",
            "barge_in": "STOPPED the bot (barge-in)", "backchannel": "kept the bot talking (backchannel)"}[e["type"]]
    bits = [what]
    if e["reason"]:
        bits.append(f"[{e['reason']}]")
    if e["p"] is not None:
        bits.append(f"P={e['p']:.2f}")
    if e["speech_s"] is not None:
        bits.append(f"after {e['speech_s']:.1f}s of speech")
    return " ".join(bits)


def clip(audio: np.ndarray, t: float, before: float, after: float) -> np.ndarray:
    """Audio around t with a quiet 1 kHz beep inserted at t."""
    i = int(t * SAMPLE_RATE)
    a = audio[max(0, i - int(before * SAMPLE_RATE)) : i]
    b = audio[i : i + int(after * SAMPLE_RATE)]
    n = int(0.08 * SAMPLE_RATE)
    beep = (0.15 * np.sin(2 * np.pi * 1000 * np.arange(n) / SAMPLE_RATE)).astype(np.float32)
    return np.concatenate([a, beep, b])


def get_key() -> str:
    try:
        import msvcrt

        return msvcrt.getwch().lower()
    except ImportError:
        return (input("> ").strip().lower() or "?")[0]


def label(session: Path, args) -> bool:
    """Returns False if the user quit."""
    import sounddevice as sd

    events, labels = load(session)
    if args.language:
        labels["language"] = args.language
    todo = [(i, e) for i, e in enumerate(events) if e["type"] in DECISIONS]
    live_marked = any(e.get("wrong") for _, e in todo)
    if args.trust_live_marks and live_marked:
        for i, e in todo:
            labels["labels"].setdefault(str(i), "wrong" if e.get("wrong") else "right")
        save(session, labels)
        print(f"{session.name}: live marks taken as labels ({len(todo)} decisions)")
        return True

    todo = [(i, e) for i, e in todo if args.redo or str(i) not in labels["labels"]]
    if not todo:
        print(f"{session.name}: all decisions labelled")
        return True
    audio = decode((session / "session.wav").read_bytes())
    if (session / "bot.wav").exists():  # turn_bot sessions: hear the bot too
        bot = decode((session / "bot.wav").read_bytes())[: audio.size]
        audio = audio.copy()
        audio[: bot.size] += 0.6 * bot
    print(f"\n=== {session.name}  ({len(todo)} decisions to label, language: {labels['language'] or '?'})")
    print("r = right  w = wrong  u = unsure  a = again  s = skip  q = quit\n")

    for k, (i, e) in enumerate(todo, 1):
        hint = "   (you marked this wrong live)" if e.get("wrong") else ""
        print(f"[{k}/{len(todo)}] {e['t']:6.2f}s  model {describe(e)}{hint}")
        seg = clip(audio, e["t"], args.context, args.after)
        while True:
            sd.play(seg, SAMPLE_RATE)
            sd.wait()
            key = get_key()
            if key == "a":
                continue
            break
        if key == "q":
            save(session, labels)
            print("saved, quitting")
            return False
        if key in ("r", "w", "u"):
            labels["labels"][str(i)] = {"r": "right", "w": "wrong", "u": "unsure"}[key]
            print(f"          -> {labels['labels'][str(i)]}")
            save(session, labels)
        else:
            print("          -> skipped")
    return True


def report(sessions: list[Path], threshold: float | None) -> None:
    rows = []  # (session, language, event, label)
    for s in sessions:
        events, labels = load(s)
        for i, lab in labels["labels"].items():
            rows.append((s.name, labels.get("language"), events[int(i)], lab))
    if not rows:
        print("no labels yet")
        return

    print(f"{len(rows)} labelled decisions in {len({r[0] for r in rows})} sessions "
          f"(languages: {', '.join(sorted({str(r[1]) for r in rows}))})\n")
    print(f"{'decision':<26}{'n':>5}{'right':>7}{'wrong':>7}{'unsure':>8}   meaning of 'wrong'")
    meaning = {"end_of_turn (eot)": "cut the user off", "end_of_turn (fallback)": "cut off after 1.5 s silence",
               "hold": "user had finished - bot answered late",
               "barge_in (eot)": "stopped for a backchannel", "barge_in (duration)": "stopped for a backchannel",
               "backchannel": "kept talking over a real interruption"}
    groups: dict[str, list[str]] = {}
    for _, _, e, lab in rows:
        groups.setdefault(e["type"] + (f" ({e['reason']})" if e["reason"] else ""), []).append(lab)
    for g, labs in sorted(groups.items()):
        print(f"{g:<26}{len(labs):>5}{labs.count('right'):>7}{labs.count('wrong'):>7}{labs.count('unsure'):>8}"
              f"   {meaning.get(g, '')}")

    # Truth for every labelled end-of-turn model call (bot silent).
    y, p = [], []
    for _, _, e, lab in rows:
        if e["p"] is None or e["bot_speaking"] or lab == "unsure" or e["type"] not in ("hold", "end_of_turn"):
            continue
        finished = (e["type"] == "end_of_turn") == (lab == "right")
        y.append(finished)
        p.append(e["p"])
    y, p = np.array(y, bool), np.array(p)
    if y.size < 5 or y.all() or not y.any():
        print(f"\n{y.size} model calls with a truth label - too few (or one class only) for the threshold table")
        return
    print(f"\nmodel calls with a truth label: {y.size} ({int(y.sum())} finished, {int((~y).sum())} not finished)")
    print(f"AUC-ROC on this voice: {auc_roc(y, p):.3f}\n")
    print(f"{'threshold':>10}{'cut-ins':>12}{'late':>10}   cut-in = ended although not finished; late = held although finished")
    thresholds = sorted({0.1, 0.149, 0.2, 0.3, 0.4, 0.5, 0.6} | ({threshold} if threshold else set()))
    for t in thresholds:
        end = p >= t
        cut = (end & ~y).sum() / max((~y).sum(), 1)
        late = (~end & y).sum() / max(y.sum(), 1)
        mark = "  <- deployed" if abs(t - 0.149) < 1e-3 else ""
        print(f"{t:>10.3f}{cut * 100:>11.0f}%{late * 100:>9.0f}%{mark}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="*", help="session folders (default: all in runs/live)")
    parser.add_argument("--language", default=None, help="store the session language, e.g. sr or en")
    parser.add_argument("--context", type=float, default=4.0, help="seconds played before the decision")
    parser.add_argument("--after", type=float, default=1.5, help="seconds played after it")
    parser.add_argument("--redo", action="store_true", help="label again decisions already labelled")
    parser.add_argument("--trust-live-marks", action="store_true")
    parser.add_argument("--report", action="store_true", help="only print the summary")
    parser.add_argument("--threshold", type=float, default=None, help="extra row in the threshold table")
    args = parser.parse_args()

    sessions = [Path(s) for s in args.sessions] or sorted(
        p for root in (LIVE, LIVE.parent / "bot") if root.exists()
        for p in root.iterdir() if (p / "events.jsonl").exists())
    if not args.report:
        for s in sessions:
            if not label(s, args):
                break
        print()
    report(sessions, args.threshold)
    return 0


if __name__ == "__main__":
    sys.exit(main())
