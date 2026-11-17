"""Streaming end-of-turn detector: audio chunks in, turn events out.

This is the piece the live demo, the replay tool and the voice-bot pipeline
all share, so a decision made live is exactly the decision a replay of the
same audio makes.

    audio chunks -> ring buffer (10 s) -> Silero VAD (32 ms frames)
                 -> speech end -> exactly DECISION_DELAY_S later: model on the
                    8 s window ending there -> end_of_turn or hold
                 -> after a hold: speech resumes (turn continues), or silence
                    reaches FALLBACK_S after speech end -> end_of_turn (fallback)

The model is called at exactly speech end + 200 ms of STREAM time (counted in
samples, not wall-clock), because that is how training windows were cut and
the delay sensitivity test showed the error trade-off moves with the call time.

Barge-in (set `bot_speaking`): user speech while the bot talks is NOT judged by
end-of-turn alone - a user who starts a real turn and pauses is "not finished"
and would be talked over (eval_bargein.py: only 35% stopped). Hybrid rule:
    barge_in      as soon as the user has spoken >= BARGE_IN_MIN_S, or
                  when a shorter segment ends and P(end) >= threshold
    backchannel   a shorter segment ending with P(end) < threshold - ignore

endpoint="staged" checks more than once: at 0.2 s it ends the turn only if the
model is sure (P >= 0.6); otherwise it looks again at 0.5 s (P >= 0.3), and the
fallback comes at 1.0 s. Accuracy rises with the silence the model has heard
(delay sensitivity test), so unsure pauses get more time instead of a cut-in;
live sessions showed the single 0.2 s check (P >= 0.149, chosen for 5% FN)
ends nearly every pause. Barge-in still uses the first check and the deployed
threshold.

endpoint="silence" is the classic voice-bot rule for comparison: the turn ends
once the user has been silent for silence_s, no model involved; barge-in stops
the bot after CLASSIC_BARGE_IN_S of user speech. Both rules can be switched on
the same detector at any time (attribute `endpoint`).

comfort_noise adds white noise of that RMS to the window the model sees (not
to the VAD). Microphones with noise suppression gate pauses to near-digital
silence (live sessions: floor ~1e-5 vs ~1e-3 in training), which the model
otherwise only ever saw as front padding.

All times in events are stream seconds from the first pushed sample.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from eot.audio import fit_window
from eot.config import DECISION_DELAY_S, SAMPLE_RATE
from eot.features import log_mel

REPO_ROOT = Path(__file__).resolve().parents[2]
WHISPER = REPO_ROOT / "data" / "raw" / "whisper-tiny"

FALLBACK_S = 1.5        # silence after which a held turn ends anyway
BARGE_IN_MIN_S = 0.85   # 95th pct of backchannel duration on et-val2
MIN_TURN_S = 0.2        # a lone sound shorter than this (breath, click) is not a turn;
                        # live sessions 2026-10-16 ended "turns" of 0.10 and 0.22 s
VAD_FRAME = 512         # Silero VAD frame at 16 kHz (32 ms)
STAGES = ((0.2, 0.6), (0.5, 0.3))  # staged rule: (seconds after speech end, threshold)
STAGED_FALLBACK_S = 1.0
SILENCE_S = 0.7         # classic rule: silence that ends a turn
CLASSIC_BARGE_IN_S = 0.3  # classic rule: user speech that stops the bot


# --------------------------------------------------------------------------- scorer


class EotScorer:
    """8 s of audio -> calibrated P(end of turn), from a .pt checkpoint or an .onnx export.

    Calibration (Platt, scripts/calibrate.py) and the default threshold come
    from <run>/calibration.json. The ONNX fp32 export is the PyTorch model, so
    it falls back to the 'pytorch' entry; any other model without an entry runs
    uncalibrated and needs an explicit threshold.

    The published smart-turn-v3 ONNX (no 'logit' output) is supported as an
    outside reference, in its own conventions: probability straight from the
    graph, threshold 0.5 by default, audio normalised and padded at the END
    (WhisperFeatureExtractor), and only the current turn as input
    (turn_audio_only - TurnDetector then cuts the window at the turn start).
    """

    SMART_TURN_THRESHOLD = 0.5

    def __init__(self, model: str | Path, device: str = "cpu", threads: int | None = None,
                 threshold: float | None = None, calibration: str | Path | None = None):
        self.path = Path(model)
        self.device = device
        if threads:
            torch.set_num_threads(threads)
        self.onnx = self.path.suffix == ".onnx"
        self.smart_turn = False
        if self.onnx:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            if threads:
                opts.intra_op_num_threads = threads
            self.session = ort.InferenceSession(str(self.path), opts, providers=["CPUExecutionProvider"])
            self.device = "cpu"
            self.smart_turn = "logit" not in [o.name for o in self.session.get_outputs()]
        # Both models are fed the current turn only, as they were trained:
        # ours on single-utterance windows front-padded with zeros
        # (eot.windows.cut), smart-turn on single-turn clips padded at the end.
        # pre_roll_s = audio kept before the VAD's turn start.
        self.pre_roll_s = 0.5 if self.smart_turn else 0.2
        if self.smart_turn:
            self.scale, self.bias, self.calibration = 1.0, 0.0, "none (smart-turn, raw probability)"
            self.threshold = threshold if threshold is not None else self.SMART_TURN_THRESHOLD
            self(np.zeros(SAMPLE_RATE, dtype=np.float32))
            return
        if not self.onnx:
            from eot.model import EotModel, whisper_dir_for

            state = torch.load(self.path, map_location=device)
            self.net = EotModel(whisper_dir_for(state), freeze_encoder=state["config"]["freeze"]).to(device).eval()
            self.net.load_state_dict(state["model"])

        self.scale, self.bias, cal_threshold, self.calibration = self._calibration(calibration)
        self.threshold = threshold if threshold is not None else cal_threshold
        if self.threshold is None:
            raise ValueError(f"no calibration entry for {self.path.name} - pass an explicit threshold")
        self(np.zeros(SAMPLE_RATE, dtype=np.float32))  # warm-up: first call is slow

    def _calibration(self, path):
        run = self.path.parent.parent if self.onnx else self.path.parent
        path = Path(path) if path else run / "calibration.json"
        entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        name = self.path.stem if self.onnx else "pytorch"
        if name not in entries and name == "eot-fp32":
            name = "pytorch"
        if name not in entries:
            return 1.0, 0.0, None, None
        e = entries[name][entries[name].get("default", "platt")]
        return e["scale"], e["bias"], e["threshold_5fn"], f"{path.name}:{name}"

    def __call__(self, audio: np.ndarray) -> tuple[float, float]:
        """Returns (calibrated probability, compute ms). Shorter audio is front-padded."""
        t0 = time.perf_counter()
        if self.smart_turn:
            feats = log_mel(fit_window(audio, align="right", pad_side="end", normalize=True), device="cpu")
            p = self.session.run(None, {"input_features": feats.unsqueeze(0).numpy()})[0]
            return float(np.asarray(p).reshape(-1)[0]), (time.perf_counter() - t0) * 1000
        feats = log_mel(fit_window(audio), device=self.device)
        if self.onnx:
            z = self.session.run(["logit"], {"input_features": feats.unsqueeze(0).cpu().numpy()})[0]
            z = float(np.asarray(z).reshape(-1)[0])
        else:
            with torch.no_grad():
                z = float(self.net(feats.unsqueeze(0)))
        p = 1.0 / (1.0 + np.exp(-(self.scale * z + self.bias)))
        return float(p), (time.perf_counter() - t0) * 1000


# --------------------------------------------------------------------------- VAD


class SileroVad:
    """Silero VAD on 512-sample frames, with hysteresis (enter >= on, stay >= off)."""

    def __init__(self, on: float = 0.5, off: float = 0.35):
        from silero_vad import load_silero_vad

        self.model = load_silero_vad()
        self.on, self.off = on, off
        self.active = False

    def __call__(self, frame: np.ndarray) -> tuple[bool, float]:
        with torch.no_grad():
            prob = float(self.model(torch.from_numpy(frame), SAMPLE_RATE))
        self.active = prob >= (self.off if self.active else self.on)
        return self.active, prob

    def reset(self) -> None:
        self.model.reset_states()
        self.active = False


# --------------------------------------------------------------------------- detector


@dataclass
class Event:
    type: str                    # speech_start | speech_end | hold | end_of_turn | resume | barge_in | backchannel | noise
    t: float                     # stream seconds
    p: float | None = None       # calibrated P(end of turn), when the model was called
    compute_ms: float | None = None
    reason: str = ""             # eot | fallback | duration
    speech_s: float | None = None  # duration of the user's speech (turn or segment)
    bot_speaking: bool = False

    def line(self) -> str:
        bits = [f"[{self.t:7.2f}s] {self.type:<12}"]
        if self.p is not None:
            bits.append(f"P={self.p:.2f}")
        if self.reason:
            bits.append(f"({self.reason})")
        if self.speech_s is not None:
            bits.append(f"speech {self.speech_s:.2f}s")
        if self.compute_ms is not None:
            bits.append(f"{self.compute_ms:.0f} ms")
        if self.bot_speaking:
            bits.append("[bot speaking]")
        return " ".join(bits)


@dataclass
class _State:
    in_speech: bool = False
    turn_open: bool = False          # user turn started and not yet ended
    turn_start: int = 0              # sample index
    seg_start: int = 0               # start of the current speech segment
    speech_end: int | None = None    # last speech end awaiting a decision
    stage: int = 0                   # checks already done for speech_end (0 = none yet)
    held: bool = False               # decision was hold, waiting for resume / fallback
    barged: bool = False             # barge-in already fired for the current segment
    speech_frames: int = 0           # consecutive speech frames (for the start debounce)


class TurnDetector:
    """Push audio, get events. Not thread-safe: call from one thread."""

    def __init__(self, scorer: EotScorer | None, vad: SileroVad | None = None, delay_s: float = DECISION_DELAY_S,
                 fallback_s: float = FALLBACK_S, barge_in_min_s: float = BARGE_IN_MIN_S,
                 min_turn_s: float = MIN_TURN_S, min_speech_frames: int = 2, buffer_s: float = 10.0,
                 endpoint: str = "model", silence_s: float = SILENCE_S,
                 classic_barge_in_s: float = CLASSIC_BARGE_IN_S, comfort_noise: float = 0.0,
                 stages=STAGES, staged_fallback_s: float = STAGED_FALLBACK_S, full_window: bool = False):
        self.scorer = scorer
        # full_window=True feeds the last 8 s of everything (previous turns
        # included) - the pre-2026-10-17 behaviour, a train/serve mismatch kept
        # only for comparison.
        self.full_window = full_window
        self.vad = vad or SileroVad()
        self.endpoint = endpoint  # "model", "staged" or "silence"; may be changed between pushes
        if endpoint != "silence" and scorer is None:
            raise ValueError(f"endpoint='{endpoint}' needs a scorer")
        self.stages = [(int(round(d * SAMPLE_RATE)), float(t)) for d, t in stages]
        self.staged_fallback = int(round(staged_fallback_s * SAMPLE_RATE))
        if self.staged_fallback <= self.stages[-1][0]:
            raise ValueError("staged fallback must come after the last check")
        self.delay = int(round(delay_s * SAMPLE_RATE))
        self.fallback = int(round(fallback_s * SAMPLE_RATE))
        self.silence = int(round(silence_s * SAMPLE_RATE))
        self.classic_barge = int(round(classic_barge_in_s * SAMPLE_RATE))
        self.comfort_noise = comfort_noise
        self.rng = np.random.default_rng(0)
        self.barge_min = int(round(barge_in_min_s * SAMPLE_RATE))
        self.min_turn = int(round(min_turn_s * SAMPLE_RATE))
        self.min_speech_frames = min_speech_frames
        self.buffer_len = int(buffer_s * SAMPLE_RATE)
        self.bot_speaking = False
        self.reset()

    def reset(self) -> None:
        self.vad.reset()
        self.buf = np.zeros(0, dtype=np.float32)
        self.buf_start = 0          # absolute sample index of buf[0]
        self.n = 0                  # samples pushed so far
        self.vad_pos = 0            # samples consumed by the VAD
        self.s = _State()

    # -- read-only status (for displays)

    @property
    def now_s(self) -> float:
        return self.n / SAMPLE_RATE

    @property
    def in_speech(self) -> bool:
        return self.s.in_speech

    @property
    def pause_since_s(self) -> float | None:
        """Stream time the current undecided/held pause started, else None."""
        return None if self.s.speech_end is None else self.s.speech_end / SAMPLE_RATE

    def rule_checks(self) -> list[tuple[float, float]]:
        """(seconds after speech end, threshold) of the current rule; [] for silence."""
        if self.endpoint == "silence":
            return []
        checks, _ = self._checks()
        return [(d / SAMPLE_RATE, t) for d, t in checks]

    def window_now(self) -> np.ndarray:
        """The model window ending at the newest sample (comfort noise included).

        Uses its own noise generator, so display probes never change the
        decisions (live and replay stay identical).
        """
        w = self._window(self.n)
        if self.comfort_noise:
            if not hasattr(self, "_probe_rng"):
                self._probe_rng = np.random.default_rng(1)
            w = w + self._probe_rng.normal(0.0, self.comfort_noise, w.size).astype(np.float32)
        return w

    # -- helpers

    def _t(self, sample: int) -> float:
        return sample / SAMPLE_RATE

    def _window(self, end: int) -> np.ndarray:
        """The (up to) 8 s of audio ending exactly at sample `end`."""
        lo = max(self.buf_start, end - 8 * SAMPLE_RATE)
        return self.buf[lo - self.buf_start : end - self.buf_start]

    def _event(self, type_: str, sample: int, **kw) -> Event:
        return Event(type_, round(self._t(sample), 3), bot_speaking=self.bot_speaking, **kw)

    # -- main entry

    def push(self, chunk: np.ndarray) -> list[Event]:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        self.buf = np.concatenate([self.buf, chunk])
        self.n += chunk.size
        if self.buf.size > self.buffer_len:
            drop = self.buf.size - self.buffer_len
            self.buf = self.buf[drop:]
            self.buf_start += drop

        events: list[Event] = []
        while self.vad_pos + VAD_FRAME <= self.n:
            frame_start = self.vad_pos
            frame = self.buf[frame_start - self.buf_start : frame_start - self.buf_start + VAD_FRAME]
            self.vad_pos += VAD_FRAME
            # Decisions due inside this frame are taken BEFORE its VAD result, at
            # the exact sample - the audio up to there is already buffered.
            events += self._timers(min(self.vad_pos, self.n))
            speech, _ = self.vad(frame)
            events += self._on_frame(speech, frame_start, self.vad_pos)
        return events

    def _on_frame(self, speech: bool, start: int, end: int) -> list[Event]:
        s, ev = self.s, []
        if speech:
            s.speech_frames += 1
            if not s.in_speech and s.speech_frames >= self.min_speech_frames:
                s.in_speech = True
                seg_start = start - (self.min_speech_frames - 1) * VAD_FRAME
                if s.speech_end is not None:
                    ev.append(self._event("resume", seg_start))
                else:
                    ev.append(self._event("speech_start", seg_start))
                if not s.turn_open:
                    s.turn_open, s.turn_start = True, seg_start
                s.seg_start = seg_start
                s.speech_end, s.stage, s.held, s.barged = None, 0, False, False
            barge_min = self.classic_barge if self.endpoint == "silence" else self.barge_min
            if s.in_speech and self.bot_speaking and not s.barged and end - s.seg_start >= barge_min:
                s.barged = True
                ev.append(self._event("barge_in", end, reason="duration", speech_s=self._t(end - s.seg_start)))
        else:
            s.speech_frames = 0
            if s.in_speech:
                s.in_speech = False
                s.speech_end, s.stage = start, 0
                ev.append(self._event("speech_end", start, speech_s=self._t(start - s.seg_start)))
        return ev

    def _checks(self) -> tuple[list[tuple[int, float]], int]:
        """(delay samples, threshold) per check, and the fallback, for the current rule."""
        if self.endpoint == "silence":
            return [(self.silence, 0.0)], 0
        if self.endpoint == "staged":
            return self.stages, self.staged_fallback
        return [(self.delay, self.scorer.threshold)], self.fallback

    def _timers(self, now: int) -> list[Event]:
        s, ev = self.s, []
        if s.in_speech or s.speech_end is None:
            return ev
        checks, fallback = self._checks()
        k = s.stage
        if k < len(checks) and now >= s.speech_end + checks[k][0]:
            due = s.speech_end + checks[k][0]
            s.stage += 1
            seg = s.speech_end - s.seg_start
            if k == 0 and s.turn_start == s.seg_start and seg < self.min_turn:
                # A lone short sound opened this "turn": ignore it, no model call.
                ev.append(self._event("noise", due, speech_s=self._t(seg)))
                s.turn_open, s.speech_end = False, None
                return ev
            if self.endpoint == "silence":
                return self._decide_silence(due, seg)
            if k > 0 and self.bot_speaking and not s.barged:
                return ev  # barge-in is decided at the first check only
            window = self._window(due)
            if not self.full_window:
                # Only the current turn, as in training (eot.windows.cut): the
                # scorer pads the rest of the 8 s with zeros.
                pre = int(self.scorer.pre_roll_s * SAMPLE_RATE)
                keep = due - max(self.buf_start, s.turn_start - pre)
                window = window[-keep:]
            if self.comfort_noise:
                window = window + self.rng.normal(0.0, self.comfort_noise, window.size).astype(np.float32)
            p, ms = self.scorer(window)
            # Barge-in keeps the deployed threshold it was evaluated with.
            threshold = self.scorer.threshold if self.bot_speaking and not s.barged else checks[k][1]
            end = p >= threshold
            if self.bot_speaking and not s.barged:
                seg = self._t(s.speech_end - s.seg_start)
                if end:
                    # The user said something complete over the bot: the bot stops,
                    # and this utterance is the whole user turn.
                    ev.append(self._event("barge_in", due, p=p, compute_ms=ms, reason="eot", speech_s=seg))
                    s.turn_open = False
                else:
                    # A backchannel is not a turn: drop it, the bot keeps the floor.
                    ev.append(self._event("backchannel", due, p=p, compute_ms=ms, speech_s=seg))
                    if s.turn_start == s.seg_start:
                        s.turn_open = False
                s.speech_end = None
                return ev
            turn = self._t(s.speech_end - s.turn_start)
            # "eot" for the first check, "eot@0.5s" for later ones
            reason = "eot" if k == 0 else f"eot@{checks[k][0] / SAMPLE_RATE:g}s"
            if end:
                ev.append(self._event("end_of_turn", due, p=p, compute_ms=ms, reason=reason, speech_s=turn))
                s.turn_open, s.speech_end, s.held = False, None, False
            else:
                ev.append(self._event("hold", due, p=p, compute_ms=ms,
                                      reason="" if k == 0 else reason.replace("eot", "check"), speech_s=turn))
                s.held = True
        elif s.held and k >= len(checks) and now >= s.speech_end + fallback:
            ev.append(self._event("end_of_turn", s.speech_end + fallback, reason="fallback",
                                  speech_s=self._t(s.speech_end - s.turn_start)))
            s.turn_open, s.speech_end, s.held = False, None, False
        return ev

    def _decide_silence(self, due: int, seg: int) -> list[Event]:
        """Classic rule: silence_s of silence ended the turn (or the short segment)."""
        s = self.s
        s.held = False
        if self.bot_speaking and not s.barged:
            # Too short to have stopped the bot: it keeps talking.
            if s.turn_start == s.seg_start:
                s.turn_open = False
            s.speech_end = None
            return [self._event("backchannel", due, reason="silence", speech_s=self._t(seg))]
        turn = self._t(s.speech_end - s.turn_start)
        s.turn_open, s.speech_end = False, None
        return [self._event("end_of_turn", due, reason="silence", speech_s=turn)]

    def flush(self) -> list[Event]:
        """End of stream: run any decision still pending as if silence followed."""
        pad = np.zeros(self.delay + self.fallback + VAD_FRAME, dtype=np.float32)
        return self.push(pad)


def events_to_jsonl(events: list[Event], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(asdict(e)) + "\n")
