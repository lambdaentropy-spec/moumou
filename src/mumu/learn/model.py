"""The duration head.

Small on purpose. Corpora with per-sign timing run to tens of hours for ASL and
LSF alike, so a larger model would memorise rather than generalise. The
bottleneck is data quality, specifically whether the duration targets are real
sign boundaries or motion-energy artefacts, not capacity.

Positivity is structural, not learned: the network emits an unconstrained score
and a softplus maps it to a duration bounded below. This removes the degenerate
optimum where the synchronisation loss is minimised by predicting zero-length
signs, rather than relying on a competing loss term to discourage it.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["DurationHead"]


class DurationHead(nn.Module):
    """Maps a gloss sequence to per-sign articulation times in seconds.

    Causal by default: the recurrence only sees glosses to its left, matching
    what is knowable in a streaming setting. ``bidirectional=True`` is valid
    when whole segments are translated before any of them is emitted, as the
    rest of this package does. It is off by default so the streaming assumption
    is never violated silently.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        min_duration: float = 0.12,
        max_duration: float = 3.0,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.min_duration = min_duration
        self.max_duration = max_duration

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim // 2, 1),
        )
        # Start near a plausible mean sign duration rather than at the softplus
        # floor.
        nn.init.constant_(self.head[-1].bias, 0.35)

    def forward(self, gloss_ids: torch.Tensor) -> torch.Tensor:
        """``[B, L]`` of vocabulary ids to ``[B, L]`` of durations in seconds."""
        x = self.embedding(gloss_ids)
        x, _ = self.rnn(x)
        raw = self.head(x).squeeze(-1)
        duration = self.min_duration + nn.functional.softplus(raw)
        return duration.clamp(max=self.max_duration)

    @torch.no_grad()
    def predict(self, gloss_ids: list[int]) -> list[float]:
        self.eval()
        out = self(torch.tensor([gloss_ids], dtype=torch.long))
        return out.squeeze(0).tolist()
