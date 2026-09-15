"""Decoding audio and fitting it into the fixed analysis window."""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf

from eot.config import SAMPLE_RATE, WINDOW_SAMPLES


def decode(raw: bytes) -> np.ndarray:
    """Decode FLAC/WAV bytes to mono float32 at SAMPLE_RATE."""
    audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = resample(audio, sr, SAMPLE_RATE)
    return audio


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear resampling. Only a fallback - the corpora here are already 16 kHz."""
    if src_rate == dst_rate:
        return audio
    duration = audio.shape[0] / src_rate
    n_out = int(round(duration * dst_rate))
    x_out = np.linspace(0.0, audio.shape[0] - 1, n_out, dtype=np.float64)
    return np.interp(x_out, np.arange(audio.shape[0]), audio).astype(np.float32)


def fit_window(audio: np.ndarray, align: str = "right") -> np.ndarray:
    """Pad or trim to exactly WINDOW_SAMPLES.

    align="right" keeps the END of the clip and pads silence in front. This is
    what an endpointing model wants: the decision depends on how the utterance
    just ended, so the informative part must never be the part that is cut.

    align="left" keeps the START and pads silence after it, which is what
    Whisper itself does for transcription.
    """
    n = audio.shape[0]
    if n == WINDOW_SAMPLES:
        return audio.astype(np.float32, copy=False)
    if n > WINDOW_SAMPLES:
        return (audio[-WINDOW_SAMPLES:] if align == "right" else audio[:WINDOW_SAMPLES]).astype(
            np.float32, copy=False
        )
    pad = np.zeros(WINDOW_SAMPLES - n, dtype=np.float32)
    return np.concatenate([pad, audio] if align == "right" else [audio, pad]).astype(np.float32)
