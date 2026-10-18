#!/usr/bin/env python
"""Stage 2 voice bot: it listens, understands, and answers - with our turn detector.

    microphone -> TurnDetector (VAD + end-of-turn model + staged rule, optional
                  speaker adaptation) -> on end_of_turn: Whisper ASR of the turn
               -> Claude (streamed, short spoken replies, conversation history)
               -> sentence by sentence: Windows text-to-speech -> speakers

While the bot talks, barge-in works as in turn_bot.py (hybrid rule): the bot
stops at once, the rest of its reply is dropped, and it listens. If you start
speaking again before its reply has begun (you were only pausing), the reply
is cancelled and your next words are joined to the same turn.

Every turn logs where the time goes - decision, ASR, first Claude token,
first audio - so the end-to-end latency of the whole bot is measured, not
guessed. Use a HEADSET (speakers would make the bot hear itself).

Needs: `pip install anthropic` and Anthropic credentials (ANTHROPIC_API_KEY).
Whisper comes through transformers (already installed); the ASR model is
downloaded from Hugging Face on first use. --llm echo runs without Claude
(the bot repeats what it understood) - useful to test ASR and timing.

Keys (console):  w = last decision wrong   q = quit

Saved to runs/voicebot/<timestamp>/: session.wav (microphone), events.jsonl
(decisions, transcripts, replies, latencies), transcript.txt, summary.json.

Usage:
    python scripts/voice_bot.py --llm echo                       # test without Claude
    python scripts/voice_bot.py                                  # Claude, English
    python scripts/voice_bot.py --language sr --adapt            # speak Serbian
"""

from __future__ import annotations

import argparse
import json
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eot.adapt import ThresholdAdapter  # noqa: E402
from eot.config import SAMPLE_RATE  # noqa: E402
from eot.runtime import EotScorer, TurnDetector  # noqa: E402
from live_mic import Decimator, open_stream, read_key  # noqa: E402

SYSTEM_PROMPT = """You are a friendly voice assistant in a spoken conversation. Your words are \
converted to speech, so:
- Answer in one or two short sentences, the way people talk. No lists, no markdown, no emoji.
- Reply in the language the user speaks.
- The user's words come from speech recognition and may contain mistakes; guess the meaning \
from context instead of commenting on errors.
- If you were interrupted, do not repeat what you already said; continue from what the user says next."""

SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


# --------------------------------------------------------------------------- ASR


class Asr:
    """Whisper through transformers on the GPU (falls back to CPU)."""

    def __init__(self, model: str, language: str | None, device: str):
        import torch
        from transformers import pipeline

        use_cuda = device == "cuda" and torch.cuda.is_available()
        self.pipe = pipeline("automatic-speech-recognition", model=model,
                             device=0 if use_cuda else -1,
                             dtype=torch.float16 if use_cuda else torch.float32)
        self.kwargs = {"task": "transcribe", **({"language": language} if language else {})}
        self(np.zeros(SAMPLE_RATE, dtype=np.float32))  # warm-up

    def __call__(self, audio: np.ndarray) -> str:
        out = self.pipe({"raw": audio, "sampling_rate": SAMPLE_RATE}, generate_kwargs=self.kwargs,
                        chunk_length_s=30)
        return out["text"].strip()


# --------------------------------------------------------------------------- LLM


class ClaudeChat:
    """Streams short replies; keeps the conversation history."""

    def __init__(self, model: str, effort: str):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model, self.effort = model, effort
        self.messages: list[dict] = []

    def reply(self, user_text: str, cancel: threading.Event):
        """Yields text chunks. The history gets what was generated (marked if cut off)."""
        self.messages.append({"role": "user", "content": user_text})
        parts = []
        with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=self.messages,
            output_config={"effort": self.effort},
            # On a policy decline the API re-runs the request on a fallback model
            # in the same call, instead of the bot going silent.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            for text in stream.text_stream:
                if cancel.is_set():
                    break
                parts.append(text)
                yield text
        said = "".join(parts).strip()
        self.messages.append({"role": "assistant",
                              "content": (said + " [interrupted]") if cancel.is_set() else (said or "...")})


class EchoChat:
    """No LLM: repeats what was understood - for testing ASR and timing."""

    def reply(self, user_text: str, cancel: threading.Event):
        yield f"I heard: {user_text}" if user_text else "I did not catch that."


# --------------------------------------------------------------------------- TTS + playback


class SapiTTS:
    """One persistent PowerShell process doing Windows text-to-speech.

    Starting PowerShell per reply costs ~0.5 s; kept running, a sentence is
    synthesised in ~0.1-0.3 s. Protocol: one JSON line {text, path} in, "ok" out.
    """

    SCRIPT = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice($args[0])
[Console]::Out.WriteLine("ready"); [Console]::Out.Flush()
while ($true) {
    $line = [Console]::In.ReadLine()
    if ($line -eq $null) { break }
    $req = $line | ConvertFrom-Json
    $s.SetOutputToWaveFile($req.path)
    $s.Speak($req.text)
    $s.SetOutputToNull()
    [Console]::Out.WriteLine("ok"); [Console]::Out.Flush()
}
"""

    def __init__(self, voice: str, workdir: Path):
        self.dir = workdir
        self.dir.mkdir(parents=True, exist_ok=True)
        script = self.dir / "tts_server.ps1"
        script.write_text(self.SCRIPT, encoding="utf-8")
        self.proc = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), voice],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        if self.proc.stdout.readline().strip() != "ready":
            raise RuntimeError("Windows text-to-speech did not start")
        self.n = 0
        self.lock = threading.Lock()

    def __call__(self, text: str) -> tuple[np.ndarray, int]:
        import soundfile as sf

        with self.lock:
            self.n += 1
            path = self.dir / f"tts_{self.n % 8}.wav"
            self.proc.stdin.write(json.dumps({"text": text, "path": str(path)}) + "\n")
            self.proc.stdin.flush()
            self.proc.stdout.readline()
            audio, rate = sf.read(path, dtype="float32")
        loud = np.flatnonzero(np.abs(audio) > 0.005)  # trim SAPI's silent lead-in / tail
        if loud.size:
            audio = audio[max(0, loud[0] - int(0.03 * rate)) : loud[-1] + int(0.08 * rate)]
        return audio, rate

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


class Player:
    """Plays queued audio chunks back to back; stop() empties the queue at once."""

    def __init__(self, sd, rate: int):
        self.q: queue.Queue = queue.Queue()
        self.cur, self.pos = None, 0
        self.active = threading.Event()  # set while anything is queued or playing
        self.stream = sd.OutputStream(samplerate=rate, channels=1, dtype="float32", callback=self._cb)
        self.stream.start()

    def _cb(self, out, frames, t, status):
        out.fill(0)
        filled = 0
        while filled < frames:
            if self.cur is None:
                try:
                    self.cur, self.pos = self.q.get_nowait(), 0
                except queue.Empty:
                    if filled == 0:
                        self.active.clear()
                    return
            n = min(frames - filled, self.cur.size - self.pos)
            out[filled : filled + n, 0] = self.cur[self.pos : self.pos + n]
            filled += n
            self.pos += n
            if self.pos >= self.cur.size:
                self.cur = None

    def play(self, audio: np.ndarray) -> None:
        self.active.set()
        self.q.put(audio.astype(np.float32))

    def stop(self) -> None:
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.cur = None
        self.active.clear()

    @property
    def speaking(self) -> bool:
        return self.active.is_set()

    def close(self) -> None:
        self.stream.stop()
        self.stream.close()


# --------------------------------------------------------------------------- one reply


class Reply(threading.Thread):
    """ASR -> LLM stream -> TTS per sentence -> player, cancellable at any step."""

    def __init__(self, turn_audio, asr, chat, tts, player, tts_rate, on_log, t_decision_wall):
        super().__init__(daemon=True)
        self.audio, self.asr, self.chat, self.tts, self.player = turn_audio, asr, chat, tts, player
        self.tts_rate, self.log = tts_rate, on_log
        self.t0 = t_decision_wall
        self.cancel = threading.Event()
        self.started_audio = threading.Event()
        self.text = ""

    def run(self) -> None:
        ms = lambda: round((time.perf_counter() - self.t0) * 1000)  # noqa: E731
        lat = {}
        user = self.asr(self.audio)
        lat["asr_ms"] = ms()
        self.log({"type": "user_said", "text": user, "asr_ms": lat["asr_ms"]})
        print(f"           YOU : {user}", flush=True)
        if self.cancel.is_set():
            return
        if not user:
            return
        buf = ""
        try:
            for chunk in self.chat.reply(user, self.cancel):
                if "llm_first_ms" not in lat:
                    lat["llm_first_ms"] = ms()
                buf += chunk
                self.text += chunk
                *done, buf = SENTENCE_END.split(buf)
                for sentence in done:
                    self._speak(sentence, lat, ms)
                if self.cancel.is_set():
                    break
            if buf.strip() and not self.cancel.is_set():
                self._speak(buf, lat, ms)
        except Exception as e:  # network / API errors must not kill the bot
            self.log({"type": "llm_error", "error": repr(e)})
            print(f"           LLM error: {e!r}", flush=True)
            return
        lat["reply_ms"] = ms()
        self.log({"type": "bot_said", "text": self.text.strip(), "cancelled": self.cancel.is_set(), **lat})
        print(f"           BOT : {self.text.strip()}   "
              f"[ASR {lat['asr_ms']} ms | first token {lat.get('llm_first_ms', '-')} ms | "
              f"first audio {lat.get('first_audio_ms', '-')} ms after the decision]", flush=True)

    def _speak(self, sentence: str, lat: dict, ms) -> None:
        if self.cancel.is_set() or not sentence.strip():
            return
        audio, rate = self.tts(sentence.strip())
        if self.cancel.is_set():
            return
        if rate != self.tts_rate:
            from eot.audio import resample

            audio = resample(audio, rate, self.tts_rate)
        self.player.play(audio)
        if not self.started_audio.is_set():
            lat["first_audio_ms"] = ms()
            self.started_audio.set()


# --------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(REPO_ROOT / "runs" / "gate-aug-seed1" / "best.pt"),
                        help="end-of-turn model")
    parser.add_argument("--stages", nargs="+", default=["0.2:0.6", "0.5:0.3"], help="seconds:threshold")
    parser.add_argument("--staged-fallback", type=float, default=1.0)
    parser.add_argument("--adapt", action="store_true", help="use / update the speaker profile (eot.adapt)")
    parser.add_argument("--profile", default=str(REPO_ROOT / "runs" / "bot" / "adapt-profile.json"))
    parser.add_argument("--comfort-noise", type=float, default=0.0)
    parser.add_argument("--asr-model", default="openai/whisper-small", help="any Whisper model on Hugging Face")
    parser.add_argument("--language", default=None, help="ASR language (en, sr, ...); default: detect")
    parser.add_argument("--llm", choices=["claude", "echo"], default="claude")
    parser.add_argument("--claude-model", default="claude-opus-5-5")
    parser.add_argument("--effort", default="low", choices=["low", "medium", "high"],
                        help="Claude effort - low keeps spoken replies fast")
    parser.add_argument("--voice", default="Microsoft Zira Desktop")
    parser.add_argument("--device", default=None, help="input device index or name")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", default=str(REPO_ROOT / "runs" / "voicebot"))
    args = parser.parse_args()

    import sounddevice as sd
    import soundfile as sf

    device = int(args.device) if args.device and args.device.isdigit() else args.device
    try:
        mic = sd.query_devices(device, "input")["name"]
    except Exception as e:
        sys.exit(f"no usable input device ({e}). Connect the headset, or pick one with --device.")

    if args.llm == "claude":
        try:
            import anthropic  # noqa: F401
        except ImportError:
            sys.exit("the Anthropic SDK is missing: pip install anthropic   (or run with --llm echo)")
        chat = ClaudeChat(args.claude_model, args.effort)
    else:
        chat = EchoChat()

    session = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    session.mkdir(parents=True, exist_ok=True)
    print(f"loading ASR ({args.asr_model}) ...", flush=True)
    asr = Asr(args.asr_model, args.language, "cuda")
    print("starting text-to-speech ...", flush=True)
    tts = SapiTTS(args.voice, session / "_tts")
    _, tts_rate = tts("Hello.")
    player = Player(sd, tts_rate)

    scorer = EotScorer(args.model, device="cpu", threads=args.threads)
    stages = [tuple(map(float, s.split(":"))) for s in args.stages]
    detector = TurnDetector(scorer, endpoint="staged", stages=stages, staged_fallback_s=args.staged_fallback,
                            comfort_noise=args.comfort_noise)
    adapter = ThresholdAdapter(detector, Path(args.profile), key=str(Path(args.model).resolve())) if args.adapt else None

    wav = sf.SoundFile(session / "session.wav", "w", samplerate=SAMPLE_RATE, channels=1, subtype="PCM_16")
    blocks: queue.Queue = queue.Queue()
    stream, rate = open_stream(sd, device, lambda indata, *_: blocks.put(indata[:, 0].copy()))
    resample = Decimator(rate // SAMPLE_RATE) if rate != SAMPLE_RATE else None

    staged_now = " ".join(f"{d / SAMPLE_RATE:g}:{t:.2f}" for d, t in detector.stages)
    print(f"\nmic   : {mic}   (use a headset!)")
    print(f"turns : {Path(args.model).parent.name}  staged {staged_now} fallback "
          f"{detector.staged_fallback / SAMPLE_RATE:g}s{'  (adapting)' if adapter else ''}")
    print(f"talk  : ASR {args.asr_model} ({args.language or 'auto'}) -> "
          f"{args.claude_model + ' effort ' + args.effort if args.llm == 'claude' else 'echo'} -> {args.voice}")
    print(f"saving: {session}")
    print("keys  : w = last decision wrong   q = quit\n\nSay something.\n")

    events: list[dict] = []
    lock = threading.Lock()

    def log(d: dict) -> None:
        with lock:
            d.setdefault("t", pushed / SAMPLE_RATE)
            events.append(d)

    audio_all: list[np.ndarray] = []
    pushed = 0
    turn_start = None        # stream seconds of the first speech of the current user turn
    last_speech_end = None
    reply: Reply | None = None
    reply_turn_start = None  # turn start of the reply in flight (to rejoin on cancel)
    last_decision = None

    def turn_audio(start: float, end: float) -> np.ndarray:
        allx = np.concatenate(audio_all) if audio_all else np.zeros(0, np.float32)
        lo, hi = max(0, int((start - 0.3) * SAMPLE_RATE)), int((end + 0.15) * SAMPLE_RATE)
        return allx[lo:hi]

    try:
        with stream:
            while True:
                key = read_key()
                if key == "q":
                    break
                if key == "w" and last_decision is not None:
                    last_decision["wrong"] = True
                    print(f"           -- marked wrong: {last_decision['type']} at {last_decision['t']:.2f}s --")
                    if adapter and (msg := adapter.on_wrong(last_decision)):
                        print(f"           {msg}")
                # Speaking = audio playing, or a reply that has started and is still
                # producing sentences (the queue is briefly empty between them).
                detector.bot_speaking = player.speaking or bool(
                    reply and reply.is_alive() and reply.started_audio.is_set() and not reply.cancel.is_set())
                if adapter and (msg := adapter.tick(pushed / SAMPLE_RATE)):
                    print(f"           {msg}")
                try:
                    block = blocks.get(timeout=0.02)
                except queue.Empty:
                    continue
                if resample:
                    block = resample(block)
                wav.write(block)
                audio_all.append(block)
                pushed += block.size

                for e in detector.push(block):
                    d = asdict(e)
                    log(d)
                    if adapter and (msg := adapter.on_event(d)):
                        print(f"           {msg}")
                    if e.type in ("speech_start", "resume"):
                        if turn_start is None:
                            turn_start = e.t
                        # Speaking again before the reply has started: it was only a pause.
                        if reply and reply.is_alive() and not reply.started_audio.is_set():
                            reply.cancel.set()
                            turn_start = reply_turn_start
                            log({"type": "reply_cancelled", "reason": "user went on"})
                            print("           -- you went on: reply cancelled, same turn continues --")
                        continue
                    if e.type == "speech_end":
                        last_speech_end = e.t
                        continue
                    if e.type in ("hold", "end_of_turn", "barge_in", "backchannel"):
                        last_decision = d
                    print(e.line(), flush=True)
                    if e.type == "barge_in":
                        player.stop()
                        if reply:
                            reply.cancel.set()
                        log({"type": "bot_stop", "reason": "barge_in"})
                        print("           -- bot stops and listens --")
                        if e.reason == "eot":  # a complete utterance over the bot: answer it
                            e_type = "end_of_turn"
                        else:
                            continue
                    else:
                        e_type = e.type
                    if e_type == "end_of_turn" and turn_start is not None and last_speech_end is not None:
                        reply_turn_start = turn_start
                        reply = Reply(turn_audio(turn_start, last_speech_end), asr, chat, tts, player,
                                      tts_rate, log, time.perf_counter())
                        reply.start()
                        turn_start = None
    except KeyboardInterrupt:
        pass
    finally:
        player.stop()
        player.close()
        tts.close()
        wav.close()
        if adapter:
            adapter.save()

    with open(session / "events.jsonl", "w", encoding="utf-8") as f:
        for d in events:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    lines = [f"{'YOU' if d['type'] == 'user_said' else 'BOT'}: {d['text']}" for d in events
             if d["type"] in ("user_said", "bot_said")]
    (session / "transcript.txt").write_text("\n".join(lines), encoding="utf-8")
    said = [d for d in events if d["type"] == "bot_said" and not d.get("cancelled")]
    lat = {k: float(np.median([d[k] for d in said if k in d])) for k in ("asr_ms", "llm_first_ms", "first_audio_ms")
           if any(k in d for d in said)}
    summary = {"seconds": pushed / SAMPLE_RATE, "turn_model": args.model, "asr_model": args.asr_model,
               "llm": args.claude_model if args.llm == "claude" else "echo", "effort": args.effort,
               "replies": len(said), "cancelled": sum(d["type"] == "reply_cancelled" for d in events),
               "barge_ins": sum(d["type"] == "barge_in" for d in events),
               "latency_ms_median_after_decision": lat,
               "adapt": adapter.describe() if adapter else None}
    (session / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n{summary['seconds']:.0f} s, {summary['replies']} replies, {summary['cancelled']} cancelled, "
          f"{summary['barge_ins']} barge-ins")
    if lat:
        print("median after the end-of-turn decision: " + ", ".join(f"{k} {v:.0f}" for k, v in lat.items()))
    print(f"saved {session}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
