"""Feature-domain augmentation: simulated microphone noise suppression.

Headset and laptop microphones with noise suppression gate pauses to near
digital silence (live sessions 2026-10-16: noise floor ~1e-5 vs ~1e-3 in the
training corpora). In Whisper log-mel features digital silence is not a
special value: eot.features.log_mel clamps everything to the window's peak
minus 8 log10 units, and after the (x + 4) / 4 shift that floor is exactly
`max(mel) - 2.0`. So a gate is simulated exactly by setting every frame whose
energy is far below the loudest frame to that floor - no audio needed, and it
works on the cached features.
"""

from __future__ import annotations

import torch

FLOOR_BELOW_PEAK = 2.0  # 8 log10 units / 4, see eot.features.log_mel


def noise_gate(mel: torch.Tensor, gap: torch.Tensor | float) -> torch.Tensor:
    """Gate frames whose mean energy is more than `gap` below the loudest frame.

    mel: [batch, n_mels, frames] normalised log-mel. gap: scalar or [batch]
    in normalised units (1.0 = 40 dB of power); 0.5-1.0 = a gate 20-40 dB
    below the loudest frame, typical of noise suppression.
    """
    floor = mel.amax(dim=(1, 2), keepdim=True) - FLOOR_BELOW_PEAK
    energy = mel.mean(dim=1, keepdim=True)                       # [B, 1, F]
    top = energy.amax(dim=2, keepdim=True)                       # [B, 1, 1]
    gap = torch.as_tensor(gap, dtype=mel.dtype, device=mel.device).reshape(-1, 1, 1)
    return torch.where(energy < top - gap, floor, mel)


def random_noise_gate(mel: torch.Tensor, p: float, gap_lo: float = 0.5, gap_hi: float = 1.0,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    """Apply noise_gate to a random share p of the batch, each with its own gap."""
    b = mel.shape[0]
    rand = torch.rand(b, generator=generator, device="cpu").to(mel.device)
    gap = gap_lo + (gap_hi - gap_lo) * torch.rand(b, generator=generator, device="cpu").to(mel.device)
    gated = noise_gate(mel, gap)
    return torch.where((rand < p).reshape(-1, 1, 1), gated, mel)
