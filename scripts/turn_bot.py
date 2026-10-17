#!/usr/bin/env python
"""A turn-taking voice bot: it does not understand you, but it takes turns.

The point is to FEEL the endpointing. When the detector decides your turn is
over, the bot answers with a fixed phrase (Windows text-to-speech). If it
answers while you were only pausing, it has cut you in; if it waits long after
you finished, it is slow. While it talks, barge-in is active: talk over it and
it stops (or, for a short "mhm", keeps going).

Three endpointing rules, cycled live with the m key:
    staged       (default) our model checked twice: answer at 0.2 s if it is
                 sure (P >= 0.6), else look again at 0.5 s (P >= 0.3),
                 fallback 1.0 s
    model        our model once at 200 ms (P >= 0.149, the 5%-FN threshold),
                 hold / fallback 1.5 s - answers fast, cuts in a lot
    silence      the classic voice-bot rule: answer after --silence seconds
                 of silence (default 0.7); barge-in after 0.3 s of speech
Barge-in for both model rules = model OR >= 0.85 s of speech.

Use a HEADSET. Through speakers the microphone hears the bot and it will
barge in on itself.

Keys (in this console window):
    w   the last decision was wrong (cut-in, late answer, wrong barge-in)
    m   next rule: staged -> model -> silence
    q   quit and save

Saved to runs/bot/<timestamp>/: session.wav (microphone only - replay.py and
label_session.py work on it), bot.wav (what the bot said, same timeline),
events.jsonl (decisions + bot_start / bot_stop, each with its endpoint rule)
and summary.json (per rule: turns, response delay, cut-ins marked, barge-ins).

Usage:
    python scripts/turn_bot.py
    python scripts/turn_bot.py --endpoint silence --silence 0.5
    python scripts/turn_bot.py --comfort-noise 0.001 --think 0.3
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import queue
import random
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eot.audio import decode  # noqa: E402
from eot.config import SAMPLE_RATE  # noqa: E402
from eot.adapt import ThresholdAdapter  # noqa: E402
from eot.runtime import EotScorer, TurnDetector  # noqa: E402
from live_mic import Decimator, open_stream, read_key  # noqa: E402

SHORT = ["Okay.", "I see.", "Mm-hm, go on.", "Right.", "Got it."]
LONG = [
    "That's interesting. Could you tell me a little more about it, and maybe give me an example of what you mean?",
    "Alright. Let me repeat that back to make sure I understood everything, and then we can move on to the next question.",
    "Thanks for explaining. I think I follow, but I would like to hear how that worked out in the end, if you remember.",
    "Okay, so if I understood you correctly, there are a few different parts to this, and we should probably go through them one by one.",
]
DECISIONS = ("hold", "end_of_turn", "barge_in", "backchannel")
TTS_CACHE = REPO_ROOT / "runs" / "bot" / "_tts"


def synthesize(text: str, voice: str) -> Path:
    """Windows SAPI text-to-speech to a cached wav (no extra package needed)."""
    TTS_CACHE.mkdir(parents=True, exist_ok=True)
    path = TTS_CACHE / (hashlib.md5(f"{voice}|{text}".encode()).hexdigest()[:12] + ".wav")
    if not path.exists():
        script = (
            "Add-Type -AssemblyName System.Speech;"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            f"$s.SelectVoice('{voice}');"
            f"$s.SetOutputToWaveFile('{path}');"
            f"$s.Speak('{text.replace(chr(39), chr(39) * 2)}');"
            "$s.Dispose()"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True, capture_output=True)
    return path


def trim(audio: np.ndarray, rate: int, level: float = 0.005, pad_s: float = 0.03) -> np.ndarray:
    """Cut TTS lead-in / trailing silence, or the bot 'talks' while silent."""
    loud = np.flatnonzero(np.abs(audio) > level)
    if loud.size == 0:
        return audio
    pad = int(pad_s * rate)
    return audio[max(0, loud[0] - pad) : loud[-1] + pad]


class Bot:
    """Plays replies, knows when it is talking, and keeps a 16 kHz track of what it said."""

    def __init__(self, sd, replies: list[tuple[str, np.ndarray, int, np.ndarray]]):
        self.sd = sd
        self.replies = replies
        self.playing = False
        self.until = 0.0
        self.track: list[list] = []  # [start_sample, audio16k, stop_sample]
        self.text = ""

    def say(self, now: float, stream_sample: int, kind: str) -> str:
        pool = [r for r in self.replies if r[0] in (SHORT if kind == "short" else LONG)]
        text, audio, rate, audio16 = random.choice(pool)
        self.sd.play(audio, rate)
        self.playing, self.until, self.text = True, now + audio.size / rate, text
        self.track.append([stream_sample, audio16, stream_sample + audio16.size])
        return text

    def stop(self, stream_sample: int) -> None:
        self.sd.stop()
        self.playing = False
        if self.track:
            self.track[-1][2] = min(self.track[-1][2], stream_sample)

    def tick(self, now: float) -> bool:
        """True if the reply just finished."""
        if self.playing and now >= self.until:
            self.playing = False
            return True
        return False

    def render(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        for start, audio, stop in self.track:
            seg = audio[: max(0, min(stop, n) - start)]
            out[start : start + seg.size] += seg
        return out


def summarize(events: list[dict]) -> dict:
    per = collections.defaultdict(lambda: collections.Counter())
    delays = collections.defaultdict(list)
    last_end = None
    for d in events:
        if d["type"] == "speech_end":
            last_end = d["t"]
        if d["type"] == "end_of_turn" and last_end is not None:
            delays[d["endpoint"]].append(d["t"] - last_end)
        if d["type"] in DECISIONS:
            key = d["type"] + (f" ({d['reason']})" if d["reason"] else "")
            per[d["endpoint"]][key] += 1
            per[d["endpoint"]][key + " WRONG"] += int(d.get("wrong", False))
    out = {}
    for ep in per:
        dl = np.array(delays[ep]) if delays[ep] else np.array([np.nan])
        out[ep] = {"counts": {k: v for k, v in per[ep].items() if v}, "turns": len(delays[ep]),
                   "response_delay_s_median": float(np.nanmedian(dl)), "response_delay_s_mean": float(np.nanmean(dl))}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--endpoint", choices=["staged", "model", "silence"], default="staged")
    parser.add_argument("--stages", nargs="+", default=["0.2:0.6", "0.5:0.3"],
                        help="staged rule checks, seconds:threshold")
    parser.add_argument("--staged-fallback", type=float, default=1.0)
    parser.add_argument("--full-window", action="store_true",
                        help="old behaviour: feed the last 8 s of everything, not only the current turn")
    parser.add_argument("--silence", type=float, default=0.7, help="seconds of silence for the classic rule")
    parser.add_argument("--model", default=str(REPO_ROOT / "runs" / "clean-seed1" / "best.pt"))
    parser.add_argument("--torch-device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--comfort-noise", type=float, default=0.0,
                        help="noise RMS added to the model window (e.g. 0.001 for noise-suppressed mics)")
    parser.add_argument("--think", type=float, default=0.0, help="extra seconds before the bot answers")
    parser.add_argument("--long-share", type=float, default=0.6, help="share of long replies (barge-in practice)")
    parser.add_argument("--voice", default="Microsoft Zira Desktop")
    parser.add_argument("--device", default=None, help="input device index or name")
    parser.add_argument("--out", default=str(REPO_ROOT / "runs" / "bot"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--adapt", action="store_true",
                        help="adapt the staged thresholds to the speaker from cut-ins / late answers (eot.adapt)")
    parser.add_argument("--profile", default=str(REPO_ROOT / "runs" / "bot" / "adapt-profile.json"),
                        help="where --adapt keeps the learned thresholds, per model")
    args = parser.parse_args()

    import sounddevice as sd
    import soundfile as sf

    random.seed(args.seed)
    device = int(args.device) if args.device and args.device.isdigit() else args.device
    try:
        mic = sd.query_devices(device, "input")["name"]
    except Exception as e:
        sys.exit(f"no usable input device ({e}). Connect the headset, or pick one with --device.")

    print("preparing bot voice ...", flush=True)
    replies = []
    for text in SHORT + LONG:
        path = synthesize(text, args.voice)
        audio, rate = sf.read(path, dtype="float32")
        audio16 = decode(path.read_bytes())
        replies.append((text, trim(audio, rate), rate, trim(audio16, SAMPLE_RATE)))
    bot = Bot(sd, replies)

    scorer = EotScorer(args.model, device=args.torch_device, threads=args.threads, threshold=args.threshold)
    stages = [tuple(map(float, s.split(":"))) for s in args.stages]
    detector = TurnDetector(scorer, endpoint=args.endpoint, silence_s=args.silence, comfort_noise=args.comfort_noise,
                            stages=stages, staged_fallback_s=args.staged_fallback, full_window=args.full_window)
    rules = ["staged", "model", "silence"]
    adapter = ThresholdAdapter(detector, Path(args.profile), key=str(Path(args.model).resolve())) if args.adapt else None

    session = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    session.mkdir(parents=True, exist_ok=True)
    wav = sf.SoundFile(session / "session.wav", "w", samplerate=SAMPLE_RATE, channels=1, subtype="PCM_16")
    blocks: queue.Queue = queue.Queue()
    stream, rate = open_stream(sd, device, lambda indata, *_: blocks.put(indata[:, 0].copy()))
    resample = Decimator(rate // SAMPLE_RATE) if rate != SAMPLE_RATE else None

    print(f"mic      : {mic}   (use a headset!)")
    staged_now = " ".join(f"{d / SAMPLE_RATE:g}:{t:.2f}" for d, t in detector.stages)  # after any profile load
    print(f"endpoint : {detector.endpoint}  (staged {staged_now} fallback {detector.staged_fallback / SAMPLE_RATE:g}s | "
          f"model {scorer.threshold:.3f} | silence {args.silence:.2f}s | comfort noise {args.comfort_noise})")
    print(f"saving   : {session}")
    print("keys     : w = last decision wrong   m = next rule (staged/model/silence)   q = quit")
    if adapter:
        print(f"adapt    : ON, starting from {adapter.describe()}  (profile {args.profile})")
    print("\nSay something to the bot.\n")

    events, last_decision, pushed = [], None, 0
    reply_at = None

    def log(d: dict) -> None:
        d["endpoint"] = detector.endpoint
        events.append(d)

    try:
        with stream:
            while True:
                key = read_key()
                if key == "q":
                    break
                if key == "m":
                    detector.endpoint = rules[(rules.index(detector.endpoint) + 1) % len(rules)]
                    print(f"           -- endpoint: {detector.endpoint} --")
                if key == "w" and last_decision is not None:
                    last_decision["wrong"] = True
                    print(f"           -- marked wrong: {last_decision['type']} at {last_decision['t']:.2f}s --")
                    if adapter and (msg := adapter.on_wrong(last_decision)):
                        print(f"           {msg}")
                try:
                    block = blocks.get(timeout=0.02)
                except queue.Empty:
                    block = None
                now = time.perf_counter()

                if bot.tick(now):
                    log({"type": "bot_stop", "t": pushed / SAMPLE_RATE, "reason": "done", "text": bot.text})
                if reply_at is not None and now >= reply_at:
                    reply_at = None
                    kind = "long" if random.random() < args.long_share else "short"
                    text = bot.say(now, pushed, kind)
                    log({"type": "bot_start", "t": pushed / SAMPLE_RATE, "reason": kind, "text": text})
                    print(f"           BOT: {text}")
                detector.bot_speaking = bot.playing
                if adapter and (msg := adapter.tick(pushed / SAMPLE_RATE)):
                    print(f"           {msg}")
                if block is None:
                    continue

                if resample:
                    block = resample(block)
                wav.write(block)
                pushed += block.size
                for e in detector.push(block):
                    d = asdict(e)
                    log(d)
                    if adapter and (msg := adapter.on_event(d)):
                        print(f"           {msg}")
                    if e.type in ("speech_end", "resume"):
                        continue
                    print(e.line(), flush=True)
                    if e.type in DECISIONS:
                        last_decision = d
                    # Only a normally ended turn gets an answer. After a barge-in the
                    # bot goes quiet and listens: answering an interruption ("wait")
                    # at once with a canned phrase made it talk straight over the
                    # user again (live sessions 2026-10-16: chains of barge-ins).
                    if e.type == "end_of_turn":
                        reply_at = now + args.think
                    if e.type == "barge_in":
                        reply_at = None
                    if e.type == "barge_in":
                        bot.stop(pushed)
                        log({"type": "bot_stop", "t": pushed / SAMPLE_RATE, "reason": "barge_in", "text": bot.text})
                        print("           -- bot stops --")
    except KeyboardInterrupt:
        pass
    finally:
        sd.stop()
        wav.close()
        if adapter:
            adapter.save()

    sf.write(session / "bot.wav", bot.render(pushed), SAMPLE_RATE, subtype="PCM_16")
    with open(session / "events.jsonl", "w", encoding="utf-8") as f:
        for d in events:
            f.write(json.dumps(d) + "\n")
    summary = {"seconds": pushed / SAMPLE_RATE, "model": args.model, "threshold": scorer.threshold,
               "silence_s": args.silence, "comfort_noise": args.comfort_noise, "think_s": args.think,
               "stages_command_line": args.stages, "stages_start": staged_now,
               "staged_fallback_s": args.staged_fallback,
               "adapt": ({"final": adapter.describe(), "changes": adapter.changes} if adapter else None),
               "by_endpoint": summarize(events)}
    (session / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{pushed / SAMPLE_RATE:.0f} s")
    for ep, s in summary["by_endpoint"].items():
        print(f"  {ep}: {s['turns']} turns, response delay median {s['response_delay_s_median']:.2f}s")
        for k, v in sorted(s["counts"].items()):
            if not k.endswith("WRONG"):
                print(f"      {k:<24}{v:>4}   marked wrong {s['counts'].get(k + ' WRONG', 0)}")
    if adapter:
        print(f"adapted thresholds: {adapter.describe()}  ({len(adapter.changes)} changes, saved to the profile)")
    print(f"saved {session}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
