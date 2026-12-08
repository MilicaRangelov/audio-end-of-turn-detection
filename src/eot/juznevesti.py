"""JuzneVesti-SR (CC BY-SA 4.0): Serbian interview show "15 minuta", host + guest.

Why: the thesis task asks for transfer to Serbian. No model ever saw Serbian in
training, and this is real conversation (two people taking turns), not read
sentences whose "end" is just the end of the file.

Source: http://hdl.handle.net/11356/1679 (Rupnik, Ljubesic, CLARIN.SI 2022).
The corpus is built for ASR: 10,811 segments of 2-30 s from 279 episodes. Each
segment has its start/end time inside the original episode, the start time of
every word, and a speaker breakdown ([role, start, end], role host/guest).
Word END times are not given, and there is one mixed channel.

How windows are made:
1. Runs: consecutive segments of one episode that touch (gap <= JOIN_GAP_S) are
   concatenated into one continuous stretch of audio, so a decision can see the
   whole current turn and what follows it.
2. Speech ends come from Silero VAD with the runtime's rules (enter after 2 speech
   frames, leave at the first non-speech frame) - the same moment at which the
   app would start its 0.2 s timer. A decision happens only if the silence lasts
   at least DECISION_DELAY_S.
3. Labels come from the speaker breakdown around that silence:

    end   (1)  the last word before the silence is host (guest), the first word
               after it is guest (host), and that is the only speaker change in
               between
    pause (0)  the same speaker before and after, no speaker change in between,
               silence <= MAX_INTERIOR_PAUSE_S
    skipped    no transcribed word right before / after the silence (music,
               noise, untranscribed speech); the change is not at this silence;
               the other speaker only says <= BACKCHANNEL_WORDS words and the
               first speaker resumes within BACKCHANNEL_RESUME_S; end of a run

A speaker change is not always a finished turn (a guest can interrupt the host),
so a sample of windows is checked by ear (scripts/spotcheck_juznevesti.py) and
the label accuracy is reported with the results.

The window holds the current speaker's turn only (from its first word, minus
TURN_MARGIN_S), ending DECISION_DELAY_S after the speech end, zero-padded in
front - the same view as AMI and the turn-only runtime.
"""

from __future__ import annotations

import collections
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from eot.config import DECISION_DELAY_S, SAMPLE_RATE
from eot.windows import MAX_INTERIOR_PAUSE_S

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "juznevesti-sr"
AUDIO = ROOT / "audio"                 # <segment>.wav, as in the archive
META = ROOT / "JuzneVesti-SR.v1.0.jsonl"
VAD_CACHE = ROOT / "vad.json"          # speech segments per run (slow to compute, so kept)

JOIN_GAP_S = 0.05
WORD_BEFORE_S = 0.3                    # a word must start inside the VAD segment (or this much before it)
BACKCHANNEL_WORDS = 2
BACKCHANNEL_RESUME_S = 3.0
TURN_MARGIN_S = 0.1
VAD_FRAME = 512
MIN_SPEECH_FRAMES = 2


@dataclass
class Segment:
    path: str          # file name inside AUDIO
    episode: str
    start: float       # in the episode
    end: float
    words: list[float]                         # word start times, segment-relative
    spans: list[tuple[str, float, float]]      # (role, start, end), segment-relative
    split: str


@dataclass
class Run:
    episode: str
    index: int                       # run number inside the episode
    segments: list[Segment]
    offsets: list[float]             # start of each segment inside the run audio (s), from real lengths

    @property
    def key(self) -> str:
        return f"{self.episode}#{self.index}"


@dataclass(frozen=True)
class JvWindow:
    episode: str
    run: str
    label: int          # 1 end, 0 pause
    kind: str           # "shift" / "hold"
    role: str           # host / guest: who was speaking before the silence
    turn_start_s: float  # run time
    speech_end_s: float
    next_speech_s: float
    pause_s: float
    split: str


def load_segments() -> list[Segment]:
    out = []
    for line in META.open(encoding="utf-8"):
        r = json.loads(line)
        sb = r["speaker_info"]["speaker_breakdown"]
        out.append(Segment(path=Path(r["path"]).name, episode=Path(r["orig_file"]).stem,
                           start=float(r["start"]), end=float(r["end"]),
                           words=[float(t) for t in r["norm_words_start_times"]],
                           spans=[(s[0], float(s[1]), float(s[2])) for s in sb], split=r["split"]))
    return out


def audio_path(seg: Segment) -> Path:
    return AUDIO / seg.path


def build_runs(segments: list[Segment]) -> list[Run]:
    """Group touching segments of one episode. Offsets use the real file lengths."""
    by_ep = collections.defaultdict(list)
    for s in segments:
        by_ep[s.episode].append(s)
    runs = []
    for ep, ss in sorted(by_ep.items()):
        ss.sort(key=lambda s: s.start)
        groups = [[ss[0]]]
        for s in ss[1:]:
            if abs(s.start - groups[-1][-1].end) <= JOIN_GAP_S:
                groups[-1].append(s)
            else:
                groups.append([s])
        for i, g in enumerate(groups):
            offs, t = [], 0.0
            for s in g:
                offs.append(t)
                p = audio_path(s)
                t += sf.info(p).frames / SAMPLE_RATE if p.exists() else (s.end - s.start)
            runs.append(Run(ep, i, g, offs))
    return runs


def run_audio(run: Run) -> np.ndarray:
    parts = []
    for s in run.segments:
        a, sr = sf.read(audio_path(s), dtype="float32", always_2d=False)
        if a.ndim > 1:
            a = a.mean(axis=1)
        if sr != SAMPLE_RATE:
            raise ValueError(f"{s.path}: {sr} Hz, expected {SAMPLE_RATE}")
        parts.append(a)
    return np.concatenate(parts)


def speech_segments(audio: np.ndarray, vad) -> list[tuple[float, float]]:
    """VAD speech segments (s) with the runtime's rules (eot.runtime.TurnDetector._on_frame)."""
    vad.reset()
    out, n_speech, in_speech, seg_start = [], 0, False, 0
    n = len(audio) // VAD_FRAME
    for k in range(n):
        start = k * VAD_FRAME
        speech, _ = vad(audio[start:start + VAD_FRAME])
        if speech:
            n_speech += 1
            if not in_speech and n_speech >= MIN_SPEECH_FRAMES:
                in_speech, seg_start = True, start - (MIN_SPEECH_FRAMES - 1) * VAD_FRAME
        else:
            n_speech = 0
            if in_speech:
                in_speech = False
                out.append((seg_start / SAMPLE_RATE, start / SAMPLE_RATE))
    if in_speech:
        out.append((seg_start / SAMPLE_RATE, n * VAD_FRAME / SAMPLE_RATE))
    return out


def _merged_spans(run: Run) -> tuple[list[list], list[float]]:
    """Speaker spans and word starts in run time; touching spans of one role merged."""
    spans, words = [], []
    for s, off in zip(run.segments, run.offsets):
        words += [off + w for w in s.words]
        for role, a, b in s.spans:
            a, b = off + a, off + b
            if spans and spans[-1][0] == role and a - spans[-1][2] <= 0.5:
                spans[-1][2] = max(spans[-1][2], b)
            else:
                spans.append([role, a, b])
    return spans, sorted(words)


def _span_at(spans, t: float) -> int | None:
    for i, (_, a, b) in enumerate(spans):
        if a - 1e-6 <= t < b + 1e-6:
            return i
    return None


CHANGE_TOL_S = 0.6     # a speaker change counts for a silence if it lies within this much of it
CLEAR_S = 1.5          # ... and no other change lies this close; a pause needs no change this close


def derive(run: Run, speech: list[tuple[float, float]], delay: float = DECISION_DELAY_S,
           max_pause: float = MAX_INTERIOR_PAUSE_S) -> tuple[list[JvWindow], collections.Counter]:
    """End/pause windows of one run, plus counts of what was skipped and why.

    The corpus' word start times (from forced alignment) can be 0.2-0.6 s off
    around a speaker change, so a change is matched to a VAD silence with a
    tolerance (CHANGE_TOL_S) instead of by the exact word order, and anything
    with a second change nearby is left out.
    """
    merged, words = _merged_spans(run)
    broken = [(min(a, b) - CLEAR_S, max(a, b) + CLEAR_S) for _, a, b in merged if b < a]
    spans = [s for s in merged if s[2] >= s[1]]
    changes = [(spans[k + 1][1], k) for k in range(len(spans) - 1) if spans[k][0] != spans[k + 1][0]]
    words_arr = np.asarray(words)
    split = collections.Counter(s.split for s in run.segments).most_common(1)[0][0]
    skipped = collections.Counter()
    out = []

    def n_words(a, b):
        return int(((words_arr >= a) & (words_arr <= b)).sum())

    for i, (s0, e0) in enumerate(speech):
        if i + 1 >= len(speech):
            skipped["end of run"] += 1
            continue
        s1, e1 = speech[i + 1]
        gap = s1 - e0
        if gap < delay:
            continue                                       # no decision would happen
        if any(a <= e0 <= b or a <= s1 <= b for a, b in broken):
            skipped["broken speaker span"] += 1
            continue
        if not n_words(s0 - WORD_BEFORE_S, e0 + WORD_BEFORE_S) or not n_words(s1 - CHANGE_TOL_S, e1):
            skipped["no word before/after"] += 1
            continue
        near = [c for c in changes if e0 - CHANGE_TOL_S <= c[0] <= s1 + CHANGE_TOL_S]
        wide = [c for c in changes if e0 - CLEAR_S <= c[0] <= s1 + CLEAR_S]
        if len(near) == 1 and len(wide) == 1:
            k = near[0][1]                                 # spans[k] -> spans[k + 1]
            nxt = spans[k + 1]
            back = k + 2 < len(spans) and spans[k + 2][1] - e0 < BACKCHANNEL_RESUME_S
            if back and n_words(nxt[1] - 1e-6, nxt[2]) <= BACKCHANNEL_WORDS:
                skipped["backchannel then resume"] += 1
                continue
            label, kind, cur = 1, "shift", spans[k]
        elif not wide:
            if gap > max_pause:
                skipped["pause longer than max"] += 1
                continue
            j = _span_at(spans, e0)
            if j is None:
                skipped["outside speaker spans"] += 1
                continue
            label, kind, cur = 0, "hold", spans[j]
        else:
            skipped["speaker change near, not clean"] += 1
            continue
        turn_start = min(max(0.0, cur[1] - TURN_MARGIN_S), max(0.0, e0 - delay))
        out.append(JvWindow(run.episode, run.key, label, kind, cur[0], turn_start, e0, s1, gap, split))
    return out, skipped


def load_vad_cache() -> dict:
    return json.loads(VAD_CACHE.read_text(encoding="utf-8")) if VAD_CACHE.exists() else {}


def save_vad_cache(cache: dict) -> None:
    tmp = VAD_CACHE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache), encoding="utf-8")
    tmp.replace(VAD_CACHE)


def window_dict(w: JvWindow) -> dict:
    return asdict(w)
