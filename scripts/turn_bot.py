#!/usr/bin/env python
"""A turn-taking voice bot: it does not understand you, but it takes turns.

The point is to SEE and FEEL the endpointing. A window shows, live, what the
detector thinks - you speaking, the pause, the model's probability with the
thresholds it is compared to, every decision - and the bot answers (a short
"ding", then a fixed phrase in a Windows voice) when it decides your turn is
over - by default a short acknowledgement ("Okay.", "Mm-hm."). While it talks, barge-in is active: talk over it and it stops (a "mhm"
should let it continue). After a barge-in it goes quiet and listens.

Pick the model from a menu at start (all trained models, eot.registry), or
with --model <key or path>. Every model must be calibrated first so the
thresholds mean the same thing: python scripts/calibrate_all.py

Endpointing rules, cycled live with m:
    staged       (default) model at 0.2 s, ends if P >= 0.6; else again at
                 0.5 s, ends if P >= 0.3; fallback 1.0 s
    model        model once at 0.2 s, P >= the 5%-FN threshold (0.149);
                 hold / fallback 1.5 s - answers fast, cuts in a lot
    silence      the classic voice-bot rule: answer after --silence seconds
                 of silence (default 0.7); barge-in after 0.3 s of speech
Barge-in for both model rules = model OR >= 0.85 s of speech.

Use a HEADSET - through speakers the microphone hears the bot.

Keys (window or console):  w = last decision wrong   m = next rule   q = quit
                           l = the bot says a long sentence now (to practise barge-in)

Saved to runs/bot/<timestamp>/: session.wav (microphone only - replay.py and
label_session.py work on it), bot.wav (what the bot played, same timeline),
events.jsonl (decisions + bot_start / bot_stop, each with its rule) and
summary.json (model, settings, and per rule: turns, response delay, marks).

Usage:
    python scripts/turn_bot.py --comfort-noise 0.001
    python scripts/turn_bot.py --model current-int8 --comfort-noise 0.001
    python scripts/turn_bot.py --reply sounds          # only ding / stop sounds, no phrases
    python scripts/turn_bot.py --no-gui                # console only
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
from eot.registry import MODELS, find  # noqa: E402
from eot.runtime import EotScorer, TurnDetector  # noqa: E402
from live_mic import Decimator, open_stream, read_key  # noqa: E402

SHORT = ["Okay.", "I see.", "Mm-hm, go on.", "Right.", "Got it.", "Sure.", "Uh-huh, and then?"]
LONG = [
    "That's interesting. Could you tell me a little more about it, and maybe give me an example of what you mean?",
    "Alright. Let me repeat that back to make sure I understood everything, and then we can move on to the next question.",
    "Thanks for explaining. I think I follow, but I would like to hear how that worked out in the end, if you remember.",
    "Okay, so if I understood you correctly, there are a few different parts to this, and we should probably go through them one by one.",
    "Hmm, I'm not completely sure about that. What made you think so in the first place, and has anyone else noticed it too?",
    "Good point. Before we continue, would you mind telling me what you would do differently if you could start over?",
]
DECISIONS = ("hold", "end_of_turn", "barge_in", "backchannel")
RULES = ["staged", "model", "silence"]
TTS_CACHE = REPO_ROOT / "runs" / "bot" / "_tts"
SPAN_S = 15.0  # seconds of history in the window


# --------------------------------------------------------------------------- audio helpers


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


def tones(freqs: list[float], rate: int, each_s: float = 0.07, volume: float = 0.15) -> np.ndarray:
    """A short earcon: consecutive sine tones with soft edges."""
    n = int(each_s * rate)
    t = np.arange(n) / rate
    fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.01)
    return np.concatenate([volume * fade * np.sin(2 * np.pi * f * t) for f in freqs]).astype(np.float32)


# --------------------------------------------------------------------------- bot


class Bot:
    """Plays replies, knows when it is talking, and keeps a 16 kHz track of what it played."""

    def __init__(self, sd, replies, rate: int, earcons: bool, phrases: bool):
        self.sd, self.replies, self.rate = sd, replies, rate
        self.earcons, self.phrases = earcons, phrases
        self.ding = tones([660, 880], rate, volume=0.05)
        self.stop_sound = tones([440, 300], rate, volume=0.04)
        self.playing, self.until, self.text = False, 0.0, ""
        self.track: list[list] = []  # [start_sample, audio16k, stop_sample]

    def _play(self, audio: np.ndarray, now: float, stream_sample: int, talking: bool) -> None:
        self.sd.play(audio, self.rate)
        audio16 = decode_like(audio, self.rate)
        self.track.append([stream_sample, audio16, stream_sample + audio16.size])
        if talking:
            self.playing, self.until = True, now + audio.size / self.rate

    def say(self, now: float, stream_sample: int, long: bool) -> str:
        """Ding, then a phrase (or only the ding with --reply sounds)."""
        parts = [self.ding, np.zeros(int(0.05 * self.rate), np.float32)] if self.earcons else []
        text = ""
        if self.phrases:
            pool = [r for r in self.replies if (r[0] in LONG) == long]
            text, audio = random.choice(pool)
            parts.append(audio)
        if parts:
            self._play(np.concatenate(parts), now, stream_sample, talking=self.phrases)
        self.text = text
        return text

    def stop(self, now: float, stream_sample: int) -> None:
        self.sd.stop()
        self.playing = False
        if self.track:
            self.track[-1][2] = min(self.track[-1][2], stream_sample)
        if self.earcons:
            self._play(self.stop_sound, now, stream_sample, talking=False)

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


def decode_like(audio: np.ndarray, rate: int) -> np.ndarray:
    """Resample played audio to 16 kHz for bot.wav (linear is fine for a log)."""
    if rate == SAMPLE_RATE:
        return audio
    from eot.audio import resample

    return resample(audio, rate, SAMPLE_RATE)


# --------------------------------------------------------------------------- session


class Session:
    """Microphone -> detector -> bot, plus everything the display needs."""

    def __init__(self, args, entry, sd, sf):
        self.args, self.entry, self.sd = args, entry, sd
        random.seed(args.seed)

        print("preparing bot voice ...", flush=True)
        replies, rate = [], None
        for text in SHORT + LONG:
            audio, rate = sf.read(synthesize(text, args.voice), dtype="float32")
            replies.append((text, trim(audio, rate)))
        self.bot = Bot(sd, replies, rate, earcons=not args.no_earcons, phrases=args.reply == "voice")

        print(f"loading {entry.label} ...", flush=True)
        self.scorer = EotScorer(entry.file, device=args.torch_device, threads=args.threads, threshold=args.threshold)
        stages = [tuple(map(float, s.split(":"))) for s in args.stages]
        self.detector = TurnDetector(self.scorer, endpoint=args.endpoint, silence_s=args.silence,
                                     comfort_noise=args.comfort_noise, stages=stages,
                                     staged_fallback_s=args.staged_fallback)

        self.dir = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.wav = sf.SoundFile(self.dir / "session.wav", "w", samplerate=SAMPLE_RATE, channels=1, subtype="PCM_16")
        self.blocks: queue.Queue = queue.Queue()
        self.stream, mic_rate = open_stream(sd, args.device, lambda indata, *_: self.blocks.put(indata[:, 0].copy()))
        self.resample = Decimator(mic_rate // SAMPLE_RATE) if mic_rate != SAMPLE_RATE else None
        self.mic = sd.query_devices(args.device, "input")["name"]

        self.events: list[dict] = []
        self.pushed = 0
        self.reply_at = None
        self.last_decision = None
        # display state, all in stream seconds
        self.speech: list[list] = []   # [start, end or None]
        self.bot_iv: list[list] = []   # [start, end or None]
        self.probes: list[tuple] = []  # (t, p)
        self.flash = None              # (text, colour, until)
        self.last_probe = -1.0

    @property
    def now_s(self) -> float:
        return self.pushed / SAMPLE_RATE

    def _log(self, d: dict) -> None:
        d["endpoint"] = self.detector.endpoint
        self.events.append(d)

    def key(self, k: str) -> bool:
        """Returns False to quit."""
        if k == "q":
            return False
        if k == "m":
            self.detector.endpoint = RULES[(RULES.index(self.detector.endpoint) + 1) % len(RULES)]
            self._say(f"-- rule: {self.detector.endpoint} --")
        if k == "l" and not self.bot.playing and self.bot.phrases:
            # a long sentence on demand, to talk over (barge-in practice)
            self.reply_at = None
            self._bot_start(time.perf_counter(), long=True)
        if k == "w" and self.last_decision is not None:
            self.last_decision["wrong"] = True
            self._say(f"-- marked wrong: {self.last_decision['type']} at {self.last_decision['t']:.2f}s --")
        return True

    def _say(self, line: str) -> None:
        print(f"           {line}", flush=True)

    def _flash(self, text: str, colour: str, seconds: float = 1.5) -> None:
        self.flash = (text, colour, self.now_s + seconds)

    def _bot_start(self, now: float, long: bool | None = None) -> None:
        if long is None:
            long = random.random() < self.args.long_share
        text = self.bot.say(now, self.pushed, long=long)
        if self.bot.playing:
            self.bot_iv.append([self.now_s, None])
        self._log({"type": "bot_start", "t": self.now_s, "reason": "reply", "text": text})
        if text:
            self._say(f"BOT: {text}")

    def _bot_stop(self, reason: str) -> None:
        if self.bot_iv and self.bot_iv[-1][1] is None:
            self.bot_iv[-1][1] = self.now_s
        self._log({"type": "bot_stop", "t": self.now_s, "reason": reason, "text": self.bot.text})

    def step(self) -> None:
        """Process everything the microphone delivered since the last call."""
        now = time.perf_counter()
        if self.bot.tick(now):
            self._bot_stop("done")
        if self.reply_at is not None and now >= self.reply_at:
            self.reply_at = None
            self._bot_start(now)
        self.detector.bot_speaking = self.bot.playing

        while True:
            try:
                block = self.blocks.get_nowait()
            except queue.Empty:
                break
            if self.resample:
                block = self.resample(block)
            self.wav.write(block)
            self.pushed += block.size
            for e in self.detector.push(block):
                self._handle(asdict(e), time.perf_counter())
        self._probe()

    def _handle(self, d: dict, now: float) -> None:
        self._log(d)
        t, kind = d["t"], d["type"]
        if kind in ("speech_start", "resume"):
            self.speech.append([t, None])
        elif kind == "speech_end":
            if self.speech and self.speech[-1][1] is None:
                self.speech[-1][1] = t
            return
        if kind == "resume":
            return
        print(_line(d), flush=True)
        if kind in DECISIONS:
            self.last_decision = d
        checks = self.detector.rule_checks()
        if kind == "end_of_turn":
            if d["reason"] == "fallback":
                fb = self.args.staged_fallback if self.detector.endpoint == "staged" else 1.5
                how = f"fallback after {fb:g} s"
            elif d["reason"] == "silence":
                how = f"{self.args.silence:g} s of silence"
            else:
                how = f"P={d['p']:.2f}"
            self._flash(f"TURN ENDED âœ“   ({how})", "#1b9e3e")
            self.reply_at = now + self.args.think  # only a normal turn end gets an answer
        elif kind == "hold":
            k = 0 if not d["reason"] else 1
            thr = checks[k][1] if k < len(checks) else float("nan")
            self._flash(f"NOT FINISHED â€“ waiting   (P={d['p']:.2f} < {thr:.2f})", "#c98a00")
        elif kind == "barge_in":
            self.reply_at = None  # after a barge-in the bot goes quiet and listens
            self.bot.stop(now, self.pushed)
            self._bot_stop("barge_in")
            self._flash("BARGE-IN!   bot stops and listens", "#d62728", 2.0)
        elif kind == "backchannel":
            self._flash("BACKCHANNEL   bot keeps talking", "#7f7f7f")
        elif kind == "noise":
            self._flash("short sound â€“ ignored", "#9a9a9a", 0.8)

    def _probe(self) -> None:
        """Model probability every 0.1 s during a pause, for the curve on screen."""
        if self.args.no_probe or self.detector.endpoint == "silence" or self.detector.in_speech:
            return
        since = self.detector.pause_since_s
        t = self.detector.now_s
        if since is None or t - since > 1.6 or t - self.last_probe < 0.1:
            return
        p, _ = self.scorer(self.detector.window_now())
        self.probes.append((t, p))
        self.last_probe = t

    def status(self) -> tuple[str, str]:
        if self.flash and self.now_s < self.flash[2]:
            return self.flash[0], self.flash[1]
        if self.bot.playing and self.detector.in_speech:
            return "YOU'RE TALKING OVER THE BOT â€¦", "#e05a00"
        if self.bot.playing:
            return "BOT SPEAKING", "#7b3fa0"
        if self.detector.in_speech:
            return "YOU'RE SPEAKING", "#1f77b4"
        since = self.detector.pause_since_s
        if since is not None:
            return f"PAUSE {int((self.detector.now_s - since) * 1000)} ms â€“ THINKING â€¦", "#e08a00"
        return "LISTENING", "#555555"

    def close(self) -> dict:
        self.sd.stop()
        self.wav.close()
        import soundfile as sf

        sf.write(self.dir / "bot.wav", self.bot.render(self.pushed), SAMPLE_RATE, subtype="PCM_16")
        with open(self.dir / "events.jsonl", "w", encoding="utf-8") as f:
            for d in self.events:
                f.write(json.dumps(d) + "\n")
        a = self.args
        summary = {"seconds": self.now_s, "model_key": self.entry.key, "model": self.entry.label,
                   "model_path": self.entry.path, "threshold": self.scorer.threshold,
                   "silence_s": a.silence, "comfort_noise": a.comfort_noise, "think_s": a.think,
                   "stages": a.stages, "staged_fallback_s": a.staged_fallback, "reply": a.reply,
                   "by_endpoint": summarize(self.events)}
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


def _line(d: dict) -> str:
    bits = [f"[{d['t']:7.2f}s] {d['type']:<12}"]
    if d.get("p") is not None:
        bits.append(f"P={d['p']:.2f}")
    if d.get("reason"):
        bits.append(f"({d['reason']})")
    if d.get("speech_s") is not None:
        bits.append(f"speech {d['speech_s']:.2f}s")
    if d.get("compute_ms") is not None:
        bits.append(f"{d['compute_ms']:.0f} ms")
    if d.get("bot_speaking"):
        bits.append("[bot speaking]")
    return " ".join(bits)


def summarize(events: list[dict]) -> dict:
    per = collections.defaultdict(collections.Counter)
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


def print_summary(summary: dict, folder: Path) -> None:
    print(f"\n{summary['model']}   {summary['seconds']:.0f} s")
    for ep, s in summary["by_endpoint"].items():
        print(f"  {ep}: {s['turns']} turns, response delay median {s['response_delay_s_median']:.2f}s")
        for k, v in sorted(s["counts"].items()):
            if not k.endswith("WRONG"):
                print(f"      {k:<26}{v:>4}   marked wrong {s['counts'].get(k + ' WRONG', 0)}")
    print(f"saved {folder}")


# --------------------------------------------------------------------------- model menu


def choose_model(arg: str | None):
    if arg:
        entry = find(arg)
    else:
        print("\nWhich model?\n")
        shown = [e for e in MODELS if e.available]
        for i, e in enumerate(shown, 1):
            print(f"  {i:>2}. {e.label:<45}{'' if e.calibrated else '  (not calibrated)'}")
        pick = input("\nnumber [1]: ").strip() or "1"
        if not pick.isdigit() or not 1 <= int(pick) <= len(shown):
            sys.exit(f"no model {pick!r}")
        entry = shown[int(pick) - 1]
    if not entry.available:
        sys.exit(f"{entry.path} not found")
    return entry


# --------------------------------------------------------------------------- window


class Window:
    """Live view: status line, you / bot lanes, probability panel with thresholds."""

    W, H, L, R = 1150, 380, 70, 20  # canvas size and left / right margin

    def __init__(self, session: Session):
        import tkinter as tk

        self.s = session
        self.root = tk.Tk()
        self.root.title("Turn-taking bot")
        self.root.configure(bg="white")
        self.title = tk.Label(self.root, font=("Segoe UI", 11), bg="white", anchor="w")
        self.title.pack(fill="x", padx=12, pady=(10, 0))
        self.status = tk.Label(self.root, font=("Segoe UI", 26, "bold"), bg="white", anchor="w")
        self.status.pack(fill="x", padx=12, pady=(4, 6))
        self.canvas = tk.Canvas(self.root, width=self.W, height=self.H, bg="white", highlightthickness=0)
        self.canvas.pack(padx=12)
        self.info = tk.Label(self.root, font=("Segoe UI", 10), bg="white", fg="#444", anchor="w", justify="left")
        self.info.pack(fill="x", padx=12, pady=(4, 10))
        self.root.bind("<Key>", self._key)
        self.root.protocol("WM_DELETE_WINDOW", self.root.quit)

    def _key(self, ev) -> None:
        if not self.s.key(ev.char.lower()):
            self.root.quit()

    def x(self, t: float) -> float:
        return self.L + (t - (self.s.now_s - SPAN_S)) / SPAN_S * (self.W - self.L - self.R)

    def run(self) -> None:
        with self.s.stream:
            self._tick()
            self.root.mainloop()
        self.root.destroy()

    def _tick(self) -> None:
        self.s.step()
        self._draw()
        self.root.after(30, self._tick)

    def _draw(self) -> None:
        c, s, now = self.canvas, self.s, self.s.now_s
        c.delete("all")
        lo = now - SPAN_S
        you, bot = (20, 50), (62, 92)
        pt, pb = 120, self.H - 30  # probability panel top / bottom
        py = lambda p: pb - p * (pb - pt)  # noqa: E731

        # time grid
        for k in range(int(SPAN_S) + 1):
            tx = self.x(now - k)
            c.create_line(tx, you[0], tx, pb, fill="#eeeeee")
            c.create_text(tx, pb + 12, text=f"-{k}s" if k else "now", fill="#888", font=("Segoe UI", 8))
        c.create_text(8, sum(you) / 2, text="You", anchor="w", font=("Segoe UI", 10, "bold"), fill="#1f77b4")
        c.create_text(8, sum(bot) / 2, text="Bot", anchor="w", font=("Segoe UI", 10, "bold"), fill="#7b3fa0")
        c.create_text(8, pt, text="P(end)", anchor="nw", font=("Segoe UI", 9, "bold"), fill="#333")

        # pause in progress
        since = s.detector.pause_since_s
        if since is not None and not s.detector.in_speech:
            c.create_rectangle(self.x(max(since, lo)), you[0], self.x(now), you[1], fill="#ffe2b8", outline="")
        for start, end in s.speech:
            end = now if end is None else end
            if end >= lo:
                c.create_rectangle(self.x(max(start, lo)), you[0], self.x(end), you[1], fill="#1f77b4", outline="")
        for start, end in s.bot_iv:
            end = now if end is None else end
            if end >= lo:
                c.create_rectangle(self.x(max(start, lo)), bot[0], self.x(end), bot[1], fill="#7b3fa0", outline="")

        # probability panel
        c.create_rectangle(self.L, pt, self.W - self.R, pb, outline="#cccccc")
        for p in (0.0, 0.5, 1.0):
            c.create_text(self.L - 6, py(p), text=f"{p:.1f}", anchor="e", fill="#888", font=("Segoe UI", 8))
        for i, (d, thr) in enumerate(s.detector.rule_checks()):
            c.create_line(self.L, py(thr), self.W - self.R, py(thr), fill="#c0392b", dash=(5, 4))
            c.create_text(self.W - self.R - 4, py(thr) - 7, anchor="e", fill="#c0392b",
                          font=("Segoe UI", 8), text=f"threshold {thr:.2f} at {d:g} s")
        pts = [(self.x(t), py(p)) for t, p in s.probes if t >= lo]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x1 - x0 < 30:  # do not join probes of different pauses
                c.create_line(x0, y0, x1, y1, fill="#999999", width=2)
        colours = {"end_of_turn": "#1b9e3e", "hold": "#c98a00", "barge_in": "#d62728",
                   "backchannel": "#7f7f7f", "noise": "#bbbbbb"}
        short = {"end_of_turn": "END", "hold": "WAIT", "barge_in": "BARGE-IN", "backchannel": "BC", "noise": "noise"}
        for d in s.events:
            if d["type"] not in colours or d["t"] < lo:
                continue
            tx, col = self.x(d["t"]), colours[d["type"]]
            c.create_line(tx, pt, tx, pb, fill=col, width=2)
            c.create_text(tx + 3, pt + 4, text=short[d["type"]], anchor="nw", fill=col, font=("Segoe UI", 8, "bold"))
            if d.get("p") is not None:
                y = py(d["p"])
                c.create_oval(tx - 5, y - 5, tx + 5, y + 5, fill=col, outline="white")
            if d.get("wrong"):
                c.create_text(tx, pb - 10, text="âœ— wrong", fill="#d62728", font=("Segoe UI", 9, "bold"))

        text, colour = s.status()
        self.status.configure(text=text, fg=colour)
        rule = s.detector.endpoint
        detail = {"staged": " / ".join(s.args.stages) + f", fallback {s.args.staged_fallback:g} s",
                  "model": f"P >= {s.scorer.threshold:.3f} at 0.2 s, fallback 1.5 s",
                  "silence": f"{s.args.silence:g} s of silence"}[rule]
        self.title.configure(text=f"Model: {s.entry.label}      Rule: {rule}  ({detail})      Mic: {s.mic}")
        counts = collections.Counter(d["type"] for d in s.events)
        wrong = sum(1 for d in s.events if d.get("wrong"))
        self.info.configure(text=(
            f"turns ended {counts['end_of_turn']}   waits {counts['hold']}   barge-ins {counts['barge_in']}   "
            f"backchannels {counts['backchannel']}   marked wrong {wrong}      "
            f"keys:  w = last decision wrong   l = long sentence (to interrupt)   m = next rule   q = quit"))


# --------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None, help="registry key or path; default: menu")
    parser.add_argument("--endpoint", choices=RULES, default="staged")
    parser.add_argument("--stages", nargs="+", default=["0.2:0.6", "0.5:0.3"], help="seconds:threshold")
    parser.add_argument("--staged-fallback", type=float, default=1.0)
    parser.add_argument("--silence", type=float, default=0.7, help="seconds of silence for the classic rule")
    parser.add_argument("--torch-device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=None, help="override the single-check threshold")
    parser.add_argument("--comfort-noise", type=float, default=0.0,
                        help="noise RMS added to the model window (0.001 for noise-suppressed mics)")
    parser.add_argument("--reply", choices=["voice", "sounds"], default="voice",
                        help="voice = ding + phrase; sounds = only the ding (no barge-in possible)")
    parser.add_argument("--no-earcons", action="store_true", help="no ding / stop sounds")
    parser.add_argument("--no-probe", action="store_true", help="no probability curve during pauses")
    parser.add_argument("--no-gui", action="store_true", help="console only")
    parser.add_argument("--think", type=float, default=0.0, help="extra seconds before the bot answers")
    parser.add_argument("--long-share", type=float, default=0.0,
                        help="share of long replies (default 0: short acknowledgements; press l for a long one)")
    parser.add_argument("--voice", default="Microsoft Zira Desktop")
    parser.add_argument("--device", default=None, help="input device index or name")
    parser.add_argument("--out", default=str(REPO_ROOT / "runs" / "bot"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.device and args.device.isdigit():
        args.device = int(args.device)

    import sounddevice as sd
    import soundfile as sf

    try:
        sd.query_devices(args.device, "input")
    except Exception as e:
        sys.exit(f"no usable input device ({e}). Connect the headset, or pick one with --device.")
    entry = choose_model(args.model)
    if not entry.calibrated and args.threshold is None:
        sys.exit(f"'{entry.label}' is not calibrated - run: python scripts/calibrate_all.py")

    session = Session(args, entry, sd, sf)
    print(f"\nmic   : {session.mic}   (use a headset!)")
    print(f"model : {entry.label}   rule: {args.endpoint}")
    print(f"saving: {session.dir}\n")
    try:
        if args.no_gui:
            print("keys: w = last decision wrong   l = long sentence   m = next rule   q = quit\n")
            with session.stream:
                while session.key(read_key() or ""):
                    session.step()
                    time.sleep(0.01)
        else:
            Window(session).run()
    except KeyboardInterrupt:
        pass
    finally:
        print_summary(session.close(), session.dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
