"""The scheduler is the piece everything else trusts, so it is tested hardest."""

from __future__ import annotations

import pytest

from mumu.sync.schedule import SignerTimeline, project_completion, schedule_signs
from mumu.types import Sign, SignKind


def sign(gloss: str, duration: float) -> Sign:
    return Sign(gloss=gloss, duration=duration, kind=SignKind.CONTENT)


def test_signs_are_serial() -> None:
    signs = [sign("A", 0.5), sign("B", 0.5), sign("C", 0.5)]
    scheduled, cursor = schedule_signs(signs, available_at=0.0, cursor=0.0)

    assert [s.start for s in scheduled] == [0.0, 0.5, 1.0]
    assert cursor == pytest.approx(1.5)
    for previous, current in zip(scheduled, scheduled[1:]):
        assert current.start >= previous.end


def test_cannot_sign_before_the_words_are_spoken() -> None:
    """The correction at the heart of this package.

    A plain cumsum would start at t=0 and report negative lag. The max-plus
    recurrence must pin the start to the availability instant.
    """
    scheduled, cursor = schedule_signs([sign("A", 0.5)], available_at=10.0, cursor=0.0)

    assert scheduled[0].start == pytest.approx(10.0)
    assert scheduled[0].end == pytest.approx(10.5)
    assert cursor == pytest.approx(10.5)
    assert scheduled[0].lag_end == pytest.approx(0.5)
    assert scheduled[0].lag_start == pytest.approx(0.0)


def test_busy_signer_delays_the_start() -> None:
    scheduled, _ = schedule_signs([sign("A", 0.5)], available_at=1.0, cursor=4.0)

    assert scheduled[0].start == pytest.approx(4.0)
    assert scheduled[0].lag_end == pytest.approx(3.5)


def test_idle_time_is_not_banked() -> None:
    """Catching up fully resets the lag; slack cannot be saved for later."""
    first, cursor = schedule_signs([sign("A", 0.2)], available_at=0.0, cursor=0.0)
    assert cursor == pytest.approx(0.2)

    second, _ = schedule_signs([sign("B", 0.5)], available_at=100.0, cursor=cursor)
    assert second[0].start == pytest.approx(100.0)
    assert second[0].lag_end == pytest.approx(0.5)


def test_lag_accumulates_when_signing_is_slower_than_speech() -> None:
    """The phenomenon the whole project exists to manage."""
    cursor = 0.0
    lags = []
    for i in range(10):
        scheduled, cursor = schedule_signs(
            [sign(f"S{i}", 1.0)], available_at=float(i) * 0.4, cursor=cursor
        )
        lags.append(scheduled[0].lag_end)

    assert lags == sorted(lags)
    assert lags[-1] > lags[0] + 4.0


def test_project_completion_matches_the_schedule() -> None:
    signs = [sign("A", 0.3), sign("B", 0.7), sign("C", 0.2)]
    scheduled, cursor = schedule_signs(signs, available_at=2.0, cursor=1.0)
    projected = project_completion([s.duration for s in signs], available_at=2.0, cursor=1.0)

    assert projected == pytest.approx(cursor)
    assert projected == pytest.approx(scheduled[-1].end)


def test_empty_input_is_a_no_op() -> None:
    scheduled, cursor = schedule_signs([], available_at=5.0, cursor=3.0)
    assert scheduled == []
    assert cursor == pytest.approx(3.0)


class TestSignerTimeline:
    def test_queue_depth_falls_as_signs_are_emitted(self) -> None:
        """The defining property of buffer occupancy.

        The original design used a cumulative count, which only ever grows. Any
        regression to that behaviour breaks the adaptive tolerance silently, so
        it is asserted directly.
        """
        timeline = SignerTimeline()
        scheduled, cursor = schedule_signs(
            [sign("A", 1.0), sign("B", 1.0), sign("C", 1.0)], available_at=0.0, cursor=0.0
        )
        timeline.enqueue(scheduled, cursor)

        assert timeline.pending_at(0.0) == 3
        assert timeline.pending_at(1.5) == 2
        assert timeline.pending_at(2.5) == 1
        assert timeline.pending_at(3.5) == 0

    def test_drain_removes_completed_signs(self) -> None:
        timeline = SignerTimeline()
        scheduled, cursor = schedule_signs(
            [sign("A", 1.0), sign("B", 1.0)], available_at=0.0, cursor=0.0
        )
        timeline.enqueue(scheduled, cursor)

        done = timeline.drain_until(1.0)
        assert [s.sign.gloss for s in done] == ["A"]
        assert timeline.total_emitted == 1
        assert len(timeline.queue) == 1

    def test_backlog_is_zero_when_idle(self) -> None:
        timeline = SignerTimeline()
        scheduled, cursor = schedule_signs([sign("A", 1.0)], available_at=0.0, cursor=0.0)
        timeline.enqueue(scheduled, cursor)

        assert timeline.backlog(0.0) == pytest.approx(1.0)
        assert timeline.backlog(5.0) == pytest.approx(0.0)


def test_negative_duration_is_rejected_at_construction() -> None:
    """Positivity is enforced by the type, not by a downstream loss term."""
    with pytest.raises(ValueError):
        Sign(gloss="X", duration=0.0)
    with pytest.raises(ValueError):
        Sign(gloss="X", duration=-1.0)
