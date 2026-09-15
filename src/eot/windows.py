"""Turning an annotated utterance into training windows.

The corpora used here do not ship a binary label. What they ship is better: the
exact times at which speech stopped. From those we cut windows ourselves, and
we cut them the way the runtime will see them - ending DECISION_DELAY_S after
speech stops - so the model never trains on a view it will not get in
production.

    positive  the terminal silence: speech stopped and the turn is over
    negative  an interior pause: speech stopped, but the speaker continues

Both kinds end the same fixed delay into their silence. Positives and negatives
therefore differ only in what the speaker did next, which is exactly the thing
the model is supposed to predict.

This module is the only place the cut rule lives. Training, evaluation and the
runtime all import it; a second implementation anywhere would be train/serve
skew.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

from eot.audio import fit_window
from eot.config import DECISION_DELAY_S, SAMPLE_RATE

# The corpus ends every utterance with its final silence span. If the last span
# stops short of `duration` by more than this, the row is malformed.
TERMINAL_TOLERANCE_S = 0.02

# A window needs some speech in it to be meaningful.
MIN_SPEECH_BEFORE_CUT_S = 0.3

# Longer than this inside a single turn is an alignment artefact.
MAX_INTERIOR_PAUSE_S = 3.0


@dataclass(frozen=True)
class Window:
    end_s: float  # where the window ends, in decoded-audio time
    label: int  # 1 = end of turn, 0 = pause within the turn
    kind: str  # "terminal" or "interior"
    speech_end_s: float  # when speech stopped, in decoded-audio time
    pause_s: float  # length of the silence the cut sits in


def timestamp_offset(decoded_samples: int, duration_s: float, sample_rate: int = SAMPLE_RATE) -> float:
    """Seconds to add to every corpus timestamp to land on the decoded audio.

    The corpus audio is MP3. Decoders emit ~90 ms of priming samples before the
    real signal, so the decoded clip is longer than `duration` by that much and
    all timestamps - which were made against the trimmed audio - are early by
    the same amount. Measured on five languages: applying this shift moves the
    median start-of-speech error from +90 ms to 0 ms.
    """
    return max(0.0, decoded_samples / sample_rate - duration_s)


def derive_windows(
    silence_spans: Iterable[Mapping[str, float]],
    duration_s: float,
    offset_s: float = 0.0,
    *,
    delay_s: float = DECISION_DELAY_S,
    min_pause_s: float = DECISION_DELAY_S,
    max_pause_s: float = MAX_INTERIOR_PAUSE_S,
) -> list[Window]:
    """Decide where to cut and what to call each cut. Pure metadata; no audio.

    delay_s      how far into the silence the window ends. Must equal what the
                 runtime waits before deciding, or training and serving diverge.
    min_pause_s  interior pauses shorter than this are not used as negatives.
                 Anything below delay_s is skipped regardless: speech resumed
                 before the runtime would have looked, so no decision happens.
    max_pause_s  interior pauses longer than this are dropped. A multi-second
                 gap inside one "turn" is an alignment error, not a pause.
    """
    spans = [(float(s["start"]), float(s["end"])) for s in silence_spans]
    if not spans:
        return []

    windows: list[Window] = []

    last_start, last_end = spans[-1]
    if abs(last_end - duration_s) > TERMINAL_TOLERANCE_S:
        return []  # not a terminal span; the row is not what we expect
    if last_start >= MIN_SPEECH_BEFORE_CUT_S:
        windows.append(
            Window(
                end_s=last_start + delay_s + offset_s,
                label=1,
                kind="terminal",
                speech_end_s=last_start + offset_s,
                pause_s=last_end - last_start,
            )
        )

    threshold = max(min_pause_s, delay_s)
    for start, end in spans[:-1]:
        pause = end - start
        if pause < threshold or pause > max_pause_s or start < MIN_SPEECH_BEFORE_CUT_S:
            continue
        windows.append(
            Window(
                end_s=start + delay_s + offset_s,
                label=0,
                kind="interior",
                speech_end_s=start + offset_s,
                pause_s=pause,
            )
        )
    return windows


def cut(audio: np.ndarray, window: Window, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Slice the audio so it ends at `window.end_s`, then fit to one model window.

    Right-aligned: the end of the utterance is what the model must see, so a
    long clip loses its beginning and a short one is padded in front.
    """
    end = int(round(window.end_s * sample_rate))
    end = min(max(end, 0), audio.shape[0])
    return fit_window(audio[:end], align="right")
