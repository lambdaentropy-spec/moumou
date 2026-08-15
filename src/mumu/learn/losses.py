"""Differentiable synchronisation loss.

Lag is something the model learns to control, not something a controller patches
at inference. This version corrects four defects that made the formulation in
the original design notes untrainable::

    cum_durations = cumsum(d_pred)
    lag           = cum_durations - speech_timestamps
    buffer_size   = cumsum(d_pred > 0)
    tau           = tau_0 + gamma * buffer_size
    L_sync        = mean(relu(lag - tau) ** 2)

1. ``cumsum`` is not a schedule. It assumes signing can begin before the words
   are spoken. The correct recurrence is max-plus,
   ``e_i = max(e_{i-1}, avail_i) + d_i``, which enforces causality. Without the
   max, lag is not lag.
2. Nothing constrains durations to be positive, so the cheapest way to minimise
   the loss is to predict zero or negative articulation times. Fixed at the
   parameterisation: the model emits durations through a softplus.
3. ``cumsum(d > 0)`` is the position index. Durations are always positive, so
   the counter only grows, tau grows without bound, and the penalty vanishes
   after a few tokens. Buffer occupancy must fall when signs are emitted.
4. Padding is unmasked, so padded positions enter both the cumulative sum and
   the mean.

One non-differentiability is deliberate: the queue-depth count feeding ``tau``
is a counting operation with zero gradient almost everywhere, so it is detached
explicitly rather than left to contribute noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

__all__ = ["SyncLossConfig", "emission_schedule", "sync_loss", "duration_loss", "total_loss"]


@dataclass(slots=True)
class SyncLossConfig:
    tau_0: float = 2.0
    gamma: float = 0.3
    tau_max: float = 8.0
    alpha: float = 0.3
    """Weight on duration accuracy."""
    beta: float = 0.5
    """Weight on synchronisation."""


def emission_schedule(
    durations: torch.Tensor,
    available_at: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Place signs on the emission timeline under the max-plus recurrence.

    Args:
        durations: predicted articulation times, ``[B, L]``, strictly positive.
        available_at: source-timeline instant each sign's content is known, ``[B, L]``.
        mask: 1.0 for real positions, 0.0 for padding, ``[B, L]``.

    Returns:
        ``end_times`` of shape ``[B, L]``: when each sign finishes.

    The loop over the sequence dimension is inherently sequential; the
    recurrence has no closed form. At the sequence lengths this model works at
    (tens of signs) that is not a bottleneck.
    """
    batch, length = durations.shape
    cursor = torch.zeros(batch, device=durations.device, dtype=durations.dtype)
    ends = []
    for i in range(length):
        m = mask[:, i]
        start = torch.maximum(cursor, available_at[:, i])
        end = start + durations[:, i]
        # Padding must not advance the cursor.
        cursor = torch.where(m > 0, end, cursor)
        ends.append(cursor)
    return torch.stack(ends, dim=1)


def _queue_depth(
    end_times: torch.Tensor,
    available_at: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Signs available but not yet finished, at each sign's completion instant.

    Detached: this is a count, with zero gradient almost everywhere.
    """
    with torch.no_grad():
        t = end_times.unsqueeze(2)  # [B, L, 1] instants
        avail = available_at.unsqueeze(1)  # [B, 1, L] sign availability
        finish = end_times.unsqueeze(1)  # [B, 1, L] sign completion
        valid = mask.unsqueeze(1)
        queued = (avail <= t) & (finish > t) & (valid > 0)
        return queued.sum(dim=2).to(end_times.dtype)


def sync_loss(
    durations: torch.Tensor,
    available_at: torch.Tensor,
    mask: torch.Tensor,
    config: SyncLossConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Penalise lag beyond a buffer-dependent tolerance.

    Returns ``(loss, diagnostics)``. Read the diagnostics: a sync loss near zero
    with a mean lag of ten seconds means the tolerance has run away.
    """
    ends = emission_schedule(durations, available_at, mask)
    lag = ends - available_at

    depth = _queue_depth(ends, available_at, mask)
    tau = torch.clamp(config.tau_0 + config.gamma * depth, max=config.tau_max)

    excess = F.relu(lag - tau)
    denom = mask.sum().clamp(min=1.0)
    loss = ((excess**2) * mask).sum() / denom

    with torch.no_grad():
        valid = mask > 0
        diagnostics = {
            "lag_mean": (lag * mask).sum() / denom,
            "lag_max": lag.masked_fill(~valid, float("-inf")).max(),
            "tau_mean": (tau * mask).sum() / denom,
            "queue_mean": (depth * mask).sum() / denom,
            "within_tolerance": ((lag <= tau) & valid).sum() / denom,
        }
    return loss, diagnostics


def duration_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    log_space: bool = True,
) -> torch.Tensor:
    """Masked regression on articulation time.

    Defaults to log space. Duration error is multiplicative in perception: 0.2s
    of error on a 0.3s sign matters far more than on a 2.0s sign. Log space also
    keeps the gradient well behaved near zero.
    """
    if log_space:
        predicted = torch.log(predicted.clamp(min=1e-3))
        target = torch.log(target.clamp(min=1e-3))
    se = (predicted - target) ** 2
    return (se * mask).sum() / mask.sum().clamp(min=1.0)


def total_loss(
    durations: torch.Tensor,
    target_durations: torch.Tensor,
    available_at: torch.Tensor,
    mask: torch.Tensor,
    config: SyncLossConfig,
    semantic: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """``L = L_sem + alpha * L_dur + beta * L_sync``.

    ``semantic`` is optional because this repository trains the duration head
    alone. Keep joint training with a translation model for later; until the
    duration head is good on its own, a joint failure is unattributable.
    """
    l_dur = duration_loss(durations, target_durations, mask)
    l_sync, diagnostics = sync_loss(durations, available_at, mask, config)

    total = config.alpha * l_dur + config.beta * l_sync
    if semantic is not None:
        total = total + semantic
        diagnostics["loss_semantic"] = semantic.detach()

    diagnostics["loss_duration"] = l_dur.detach()
    diagnostics["loss_sync"] = l_sync.detach()
    diagnostics["loss_total"] = total.detach()
    return total, diagnostics
