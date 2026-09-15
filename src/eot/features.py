"""Whisper-compatible log-mel front-end.

Reimplemented rather than imported so training, evaluation and the ONNX runtime
all share one definition. The steps follow Whisper's `log_mel_spectrogram`
exactly: 400-point STFT with a 160 hop, Slaney-normalised mel filters, log10,
a per-utterance 8 dB dynamic-range floor, then a shift into roughly [-1, 1].

The dynamic-range floor is per utterance, not per batch or per corpus. Getting
that wrong changes every feature value and is invisible until the numbers come
out subtly wrong, so it is worth stating plainly here.
"""

from __future__ import annotations

import functools

import numpy as np
import torch
import torchaudio.functional as AF

from eot.config import HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE, WINDOW_FRAMES


@functools.lru_cache(maxsize=4)
def mel_filters(device: str = "cpu") -> torch.Tensor:
    """[n_mels, n_freqs] Slaney mel filterbank, as used by Whisper."""
    fb = AF.melscale_fbanks(
        n_freqs=N_FFT // 2 + 1,
        f_min=0.0,
        f_max=SAMPLE_RATE / 2.0,
        n_mels=N_MELS,
        sample_rate=SAMPLE_RATE,
        norm="slaney",
        mel_scale="slaney",
    )
    return fb.T.contiguous().to(device)


@functools.lru_cache(maxsize=4)
def _window(device: str = "cpu") -> torch.Tensor:
    return torch.hann_window(N_FFT, device=device)


def log_mel(audio: torch.Tensor | np.ndarray, device: str = "cpu") -> torch.Tensor:
    """Log-mel spectrogram of one or more fixed-length windows.

    Accepts [samples] or [batch, samples]; returns [n_mels, frames] or
    [batch, n_mels, frames] with frames == WINDOW_FRAMES.
    """
    if isinstance(audio, np.ndarray):
        audio = torch.from_numpy(audio)
    audio = audio.to(device=device, dtype=torch.float32)
    single = audio.ndim == 1
    if single:
        audio = audio.unsqueeze(0)

    stft = torch.stft(
        audio,
        N_FFT,
        HOP_LENGTH,
        window=_window(device),
        center=True,
        return_complex=True,
    )
    # Whisper drops the final frame, which centring adds beyond the signal.
    magnitudes = stft[..., :-1].abs() ** 2

    mel = mel_filters(device) @ magnitudes
    log_spec = torch.clamp(mel, min=1e-10).log10()

    # 8 dB floor relative to each utterance's own peak.
    peak = log_spec.amax(dim=(-2, -1), keepdim=True)
    log_spec = torch.maximum(log_spec, peak - 8.0)
    log_spec = (log_spec + 4.0) / 4.0

    if log_spec.shape[-1] != WINDOW_FRAMES:
        raise ValueError(
            f"expected {WINDOW_FRAMES} frames, got {log_spec.shape[-1]} - "
            "the input was not exactly one window long"
        )
    return log_spec.squeeze(0) if single else log_spec
