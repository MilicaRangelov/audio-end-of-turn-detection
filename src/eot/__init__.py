"""End-of-turn detection: shared modules for training, evaluation and runtime."""

from eot.config import HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE, WINDOW_FRAMES, WINDOW_SECONDS

__all__ = [
    "SAMPLE_RATE",
    "N_FFT",
    "HOP_LENGTH",
    "N_MELS",
    "WINDOW_SECONDS",
    "WINDOW_FRAMES",
]
