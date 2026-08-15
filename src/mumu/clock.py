"""Time sources.

A latency system must never call ``time.time()`` directly in its logic, or it
becomes untestable and unreplayable. Every stage that needs the current instant
takes a `Clock`.

`SimulatedClock` is the default for development: it lets a 10-minute recording be
replayed in milliseconds, deterministically, with identical results every run.
"""

from __future__ import annotations

import time
from typing import Protocol, runtime_checkable

__all__ = ["Clock", "SimulatedClock", "WallClock"]


@runtime_checkable
class Clock(Protocol):
    def now(self) -> float:
        """Seconds since the session began."""
        ...

    def sleep(self, seconds: float) -> None:
        """Advance to ``now() + seconds``."""
        ...


class SimulatedClock:
    """A clock that only moves when told to.

    Use for replay, tests, and offline evaluation.
    """

    __slots__ = ("_t",)

    def __init__(self, start: float = 0.0) -> None:
        self._t = start

    def now(self) -> float:
        return self._t

    def sleep(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("cannot sleep for a negative duration")
        self._t += seconds

    def advance_to(self, instant: float) -> None:
        """Jump forward to ``instant``. Never moves backwards."""
        self._t = max(self._t, instant)

    def __repr__(self) -> str:
        return f"SimulatedClock(t={self._t:.3f})"


class WallClock:
    """Real time, measured from construction. Use in a live deployment."""

    __slots__ = ("_origin",)

    def __init__(self) -> None:
        self._origin = time.monotonic()

    def now(self) -> float:
        return time.monotonic() - self._origin

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)

    def __repr__(self) -> str:
        return f"WallClock(t={self.now():.3f})"
