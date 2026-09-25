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


def zero_mean_unit_var(audio: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Normalise a waveform to zero mean and unit variance.

    This is what transformers' WhisperFeatureExtractor does when
    `do_normalize=True`, applied to the real samples only - before any padding.
    """
    return ((audio - audio.mean()) / np.sqrt(audio.var() + eps)).astype(np.float32)


def fit_window(
    audio: np.ndarray, align: str = "right", pad_side: str | None = None, normalize: bool = False
) -> np.ndarray:
    """Pad or trim to exactly WINDOW_SAMPLES.

    Two independent decisions, which are easy to conflate:

    align     which end of a TOO-LONG clip to keep. "right" keeps the end, and
              that is what an endpointing model needs: the decision depends on
              how the utterance just finished, so the informative part must
              never be the part that is cut.
    pad_side  where the padding goes for a TOO-SHORT clip. Defaults to the side
              opposite the kept audio ("start" for align="right"), which puts
              the speech flush against the end of the window.

    smart-turn-v3 uses align="right" with pad_side="end" and normalize=True,
    because WhisperFeatureExtractor pads on the right by default. Matching it
    matters when comparing against that model - the position of speech inside
    the window is part of what the model learned.
    """
    if pad_side is None:
        pad_side = "start" if align == "right" else "end"

    n = audio.shape[0]
    if n > WINDOW_SAMPLES:
        audio = audio[-WINDOW_SAMPLES:] if align == "right" else audio[:WINDOW_SAMPLES]
        n = WINDOW_SAMPLES

    if normalize:
        audio = zero_mean_unit_var(audio)

    if n == WINDOW_SAMPLES:
        return audio.astype(np.float32, copy=False)

    pad = np.zeros(WINDOW_SAMPLES - n, dtype=np.float32)
    parts = [pad, audio] if pad_side == "start" else [audio, pad]
    return np.concatenate(parts).astype(np.float32)
