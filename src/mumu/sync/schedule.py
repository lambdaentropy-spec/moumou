"""Emission scheduling: placing signs on the output timeline.

A sign cannot be articulated before the signer has finished the previous sign
(articulation is serial) or before the source content has been heard
(causality). The emission timeline therefore follows a max-plus recurrence:

    start_i = max(cursor, available_at_i)
    end_i   = start_i + duration_i
    cursor  = end_i

A plain cumulative sum of durations models only the serial constraint. It
assumes the signer can begin with material not yet spoken, which makes the
resulting lag meaningless and, during training, minimisable by predicting zero
durations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..types import ScheduledSign, Sign

__all__ = ["schedule_signs", "project_completion", "SignerTimeline"]


def schedule_signs(
    signs: list[Sign],
    available_at: float,
    cursor: float,
    segment_index: int = 0,
) -> tuple[list[ScheduledSign], float]:
    """Place signs on the emission timeline.

    Args:
        signs: signs to emit, in articulation order.
        available_at: source-timeline instant the content became known.
        cursor: instant the signer becomes free.
        segment_index: tag propagated onto each scheduled sign.

    Returns:
        The scheduled signs and the new cursor.
    """
    scheduled: list[ScheduledSign] = []
    t = cursor
    for sign in signs:
        start = max(t, available_at)
        end = start + sign.duration
        scheduled.append(
            ScheduledSign(
                sign=sign,
                start=start,
                end=end,
                segment_index=segment_index,
                available_at=available_at,
            )
        )
        t = end
    return scheduled, t


def project_completion(
    durations: list[float], available_at: float, cursor: float
) -> float:
    """Return when the signer would finish if this batch were emitted as-is.

    Cheap enough to call speculatively, which is what lets the policy compare
    candidate sign sequences before committing to one.
    """
    t = max(cursor, available_at)
    for d in durations:
        t += d
    return t


@dataclass
class SignerTimeline:
    """Mutable state of the output channel.

    Queue depth is the buffer occupancy the policy reads. It decreases as signs
    are emitted, unlike a running count of signs seen, which only grows and
    would let the adaptive tolerance run away.
    """

    cursor: float = 0.0
    """Emission-timeline instant at which the signer becomes free."""

    queue: list[ScheduledSign] = field(default_factory=list)
    """Signs scheduled but not yet articulated, oldest first."""

    total_emitted: int = 0

    def pending_at(self, now: float) -> int:
        """Number of scheduled signs not finished by now."""
        return sum(1 for s in self.queue if s.end > now)

    def drain_until(self, now: float) -> list[ScheduledSign]:
        """Remove and return every sign fully articulated by now."""
        done = [s for s in self.queue if s.end <= now]
        self.queue = [s for s in self.queue if s.end > now]
        self.total_emitted += len(done)
        return done

    def enqueue(self, scheduled: list[ScheduledSign], new_cursor: float) -> None:
        self.queue.extend(scheduled)
        self.cursor = new_cursor

    def backlog(self, now: float) -> float:
        """Seconds of articulation still owed at now. Zero if idle."""
        return max(0.0, self.cursor - now)

    def reset(self) -> None:
        self.cursor = 0.0
        self.queue.clear()
        self.total_emitted = 0
