"""Core value types shared by every pipeline stage.

Two timelines exist and must not be confused: the source timeline records when
words were spoken, the emission timeline records when signs are articulated.
Both are in seconds from session start, and lag is always the difference.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

__all__ = [
    "SignKind",
    "Word",
    "Segment",
    "Sign",
    "ScheduledSign",
    "Emission",
]


class SignKind(str, Enum):
    """Role of a sign, which determines whether it may be compressed away."""

    CONTENT = "content"
    FUNCTION = "function"
    TRANSITION = "transition"
    FILLER = "filler"

    @property
    def is_droppable(self) -> bool:
        """True if removing this sign loses no propositional content."""
        return self in (SignKind.FILLER, SignKind.TRANSITION)


@dataclass(frozen=True, slots=True)
class Word:
    """A recognised source word and the span over which it was spoken."""

    text: str
    start: float
    end: float

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(
                f"word {self.text!r} ends ({self.end}) before it starts ({self.start})"
            )

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True, slots=True)
class Segment:
    """A group of words translated as a unit."""

    index: int
    words: tuple[Word, ...]
    boundary_reason: str = "unknown"

    @property
    def source_start(self) -> float:
        return self.words[0].start

    @property
    def source_end(self) -> float:
        """Instant the segment became translatable, and the lag reference point."""
        return self.words[-1].end

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    def __len__(self) -> int:
        return len(self.words)


@dataclass(frozen=True, slots=True)
class Sign:
    """A sign to articulate, with its predicted articulation time in seconds."""

    gloss: str
    duration: float
    kind: SignKind = SignKind.CONTENT
    source_word: str | None = None

    def __post_init__(self) -> None:
        if self.duration <= 0:
            raise ValueError(
                f"sign {self.gloss!r} has non-positive duration {self.duration}"
            )


@dataclass(frozen=True, slots=True)
class ScheduledSign:
    """A sign placed on the emission timeline."""

    sign: Sign
    start: float
    end: float
    segment_index: int
    available_at: float
    """Source-timeline instant at which this sign's content became known."""

    @property
    def lag_start(self) -> float:
        """Delay between content becoming available and the sign beginning."""
        return self.start - self.available_at

    @property
    def lag_end(self) -> float:
        """Delay until the sign completes. Information is not delivered before this."""
        return self.end - self.available_at


@dataclass(frozen=True, slots=True)
class Emission:
    """Record of what the pipeline decided to do with one segment.

    Verbose by design: this record is the measurement instrument, and carries
    every number needed to evaluate a run.
    """

    segment_index: int
    source_text: str
    source_start: float
    source_end: float

    mode: str
    reason: str
    signs: tuple[ScheduledSign, ...]
    dropped: tuple[Sign, ...] = ()

    tau: float = 0.0
    """Tolerance in force when this segment was scheduled."""
    pending_before: int = 0
    """Signs still queued when this segment arrived."""
    projected_lag: float = 0.0
    """Lag predicted before emitting."""
    sync_debt: float = 0.0
    """Lag the policy wanted to shed but was not permitted to."""

    @property
    def emission_start(self) -> float:
        return self.signs[0].start if self.signs else self.source_end

    @property
    def emission_end(self) -> float:
        return self.signs[-1].end if self.signs else self.source_end

    @property
    def realised_lag(self) -> float:
        """Actual lag once the segment finished being signed."""
        return self.emission_end - self.source_end

    @property
    def dropped_content(self) -> tuple[Sign, ...]:
        """Dropped signs that carried meaning. Normally empty."""
        return tuple(s for s in self.dropped if not s.kind.is_droppable)

    @property
    def glosses(self) -> list[str]:
        return [s.sign.gloss for s in self.signs]
