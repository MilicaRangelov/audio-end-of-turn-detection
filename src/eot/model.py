"""Whisper-Tiny encoder with an 8-second context and a linear end-of-turn head.

Whisper's encoder is built for 30 s of audio: 3000 mel frames, halved by the
second convolution to 1500 positions, each with a fixed sinusoidal positional
embedding. We feed 8 s (800 frames -> 400 positions). Two things must change
together, or the forward pass either raises or silently uses the wrong
positions:

  1. `config.max_source_positions` - the forward pass derives its length check
     from it (`max_source_positions * 2 == mel frames`).
  2. `embed_positions` - a 1500-row table; we keep the first 400 rows. They are
     sinusoidal, so the first 400 are exactly what a 400-position encoder
     would have had. They stay frozen, as in the original.

Pooling is concat(last frame, mean over frames). Windows are right-aligned, so
the last frame is the most recent 20 ms of audio - the part that carries the
end-of-turn cue - and the mean gives context. That is 2 x 384 = 768 features
into a single logit.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from transformers import WhisperModel

from eot.config import WINDOW_FRAMES

POSITIONS = WINDOW_FRAMES // 2  # conv2 has stride 2

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
# Head input = 2 x d_model (last frame + mean), so the head shape names the encoder.
_BY_HEAD_WIDTH = {768: "whisper-tiny", 1024: "whisper-base", 1536: "whisper-small"}


def whisper_dir_for(state: dict) -> Path:
    """Encoder folder a checkpoint was trained with.

    New checkpoints store it as state["whisper"] (folder name under data/raw).
    Older ones (all Whisper-Tiny) are recognised from the head width.
    """
    name = state.get("whisper")
    if name is None:
        width = state["model"]["head.weight"].shape[1]
        if width not in _BY_HEAD_WIDTH:
            raise ValueError(f"cannot tell the encoder from head width {width}")
        name = _BY_HEAD_WIDTH[width]
    return RAW / Path(name).name


class EotModel(nn.Module):
    def __init__(self, whisper_dir: str | Path, freeze_encoder: bool = False):
        super().__init__()
        encoder = WhisperModel.from_pretrained(str(whisper_dir)).encoder
        self._shorten_context(encoder)
        self.encoder = encoder
        d = encoder.config.d_model
        self.head = nn.Linear(2 * d, 1)
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    @staticmethod
    def _shorten_context(encoder: nn.Module) -> None:
        table = encoder.embed_positions.weight.data[:POSITIONS].clone()
        encoder.embed_positions = nn.Embedding(POSITIONS, table.shape[1])
        encoder.embed_positions.weight.data.copy_(table)
        encoder.embed_positions.requires_grad_(False)
        encoder.max_source_positions = POSITIONS
        encoder.config.max_source_positions = POSITIONS

    def features(self, mel: torch.Tensor) -> torch.Tensor:
        """[batch, 80, 800] -> [batch, 2 * d_model]."""
        if self.freeze_encoder:
            with torch.no_grad():
                h = self.encoder(input_features=mel).last_hidden_state
        else:
            h = self.encoder(input_features=mel).last_hidden_state
        return torch.cat([h[:, -1], h.mean(dim=1)], dim=-1)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Returns logits [batch]. Apply sigmoid for probabilities."""
        return self.head(self.features(mel)).squeeze(-1)

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_groups(self, head_lr: float, encoder_lr: float) -> list[dict]:
        groups = [{"params": self.head.parameters(), "lr": head_lr}]
        if not self.freeze_encoder:
            groups.append(
                {"params": [p for p in self.encoder.parameters() if p.requires_grad], "lr": encoder_lr}
            )
        return groups
