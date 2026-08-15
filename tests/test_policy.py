"""Policy behaviour, including the guarantees about not dropping meaning."""

from __future__ import annotations

import pytest

from mumu.sync.policy import Mode, PassthroughPolicy, ThresholdPolicy
from mumu.types import Sign, SignKind


def content(gloss: str, duration: float = 0.5) -> Sign:
    return Sign(gloss=gloss, duration=duration, kind=SignKind.CONTENT)


def filler(gloss: str, duration: float = 0.3) -> Sign:
    return Sign(gloss=gloss, duration=duration, kind=SignKind.FILLER)


def transition(gloss: str, duration: float = 0.3) -> Sign:
    return Sign(gloss=gloss, duration=duration, kind=SignKind.TRANSITION)


class TestTolerance:
    def test_tolerance_grows_with_queue_depth(self) -> None:
        policy = ThresholdPolicy(tau_0=2.0, gamma=0.3)
        assert policy.tolerance(0) == pytest.approx(2.0)
        assert policy.tolerance(4) == pytest.approx(3.2)

    def test_tolerance_is_capped(self) -> None:
        """Without a ceiling, a deep queue disables the controller
        entirely."""
        policy = ThresholdPolicy(tau_0=2.0, gamma=0.3, tau_max=4.0)
        assert policy.tolerance(1000) == pytest.approx(4.0)

    def test_tolerance_is_actually_used_in_the_decision(self) -> None:
        """The original controller computed tau and then ignored it."""
        signs = [content("A", 1.0), content("B", 1.0)]
        lenient = ThresholdPolicy(tau_0=10.0, gamma=0.0)
        strict = ThresholdPolicy(tau_0=0.5, gamma=0.0)

        assert lenient.decide(signs, 0.0, 0.0, 0).mode is Mode.SYNC
        assert strict.decide(signs, 0.0, 0.0, 0).mode is not Mode.SYNC


class TestEscalation:
    def test_within_tolerance_stays_in_sync(self) -> None:
        policy = ThresholdPolicy(tau_0=2.0)
        decision = policy.decide([content("A", 0.5)], available_at=0.0, cursor=0.0, pending=0)

        assert decision.mode is Mode.SYNC
        assert decision.dropped == []
        assert len(decision.signs) == 1

    def test_compression_removes_only_non_content(self) -> None:
        policy = ThresholdPolicy(tau_0=0.5, gamma=0.0)
        signs = [content("A"), filler("EUH"), transition("DONC"), content("B")]
        decision = policy.decide(signs, available_at=0.0, cursor=0.0, pending=0)

        assert decision.mode is Mode.COMPRESS
        assert [s.gloss for s in decision.signs] == ["A", "B"]
        assert {s.gloss for s in decision.dropped} == {"EUH", "DONC"}
        assert all(s.kind.is_droppable for s in decision.dropped)

    def test_compression_removes_immediate_repetitions(self) -> None:
        policy = ThresholdPolicy(tau_0=0.5, gamma=0.0)
        signs = [content("A"), content("A"), content("B")]
        decision = policy.decide(signs, available_at=0.0, cursor=0.0, pending=0)

        assert [s.gloss for s in decision.signs] == ["A", "B"]


class TestContentProtection:
    """The guarantees that make the system honest rather than merely fast."""

    def test_content_is_never_dropped_by_default(self) -> None:
        policy = ThresholdPolicy(tau_0=0.1, gamma=0.0, summarise_margin=0.1)
        signs = [content(f"C{i}", 1.0) for i in range(8)]
        decision = policy.decide(signs, available_at=0.0, cursor=0.0, pending=0)

        assert decision.mode is not Mode.SUMMARISE
        assert [s.gloss for s in decision.signs] == [s.gloss for s in signs]
        assert decision.dropped == []

    def test_unshed_lag_is_recorded_as_debt(self) -> None:
        """Being visibly late is preferable to silently omitting."""
        policy = ThresholdPolicy(tau_0=0.1, gamma=0.0, summarise_margin=0.1)
        signs = [content(f"C{i}", 1.0) for i in range(8)]
        decision = policy.decide(signs, available_at=0.0, cursor=0.0, pending=0)

        assert decision.sync_debt > 0
        assert "content drop" in decision.reason

    def test_summarise_requires_explicit_permission(self) -> None:
        signs = [content(f"C{i}", 1.0) for i in range(8)] + [filler("EUH")]
        allowed = ThresholdPolicy(
            tau_0=0.1, gamma=0.0, summarise_margin=0.1, allow_content_drop=True
        )
        decision = allowed.decide(signs, available_at=0.0, cursor=0.0, pending=0)

        assert decision.mode is Mode.SUMMARISE
        assert len(decision.signs) < len(signs)
        assert decision.sync_debt == 0.0

    def test_never_reduced_below_the_floor(self) -> None:
        policy = ThresholdPolicy(
            tau_0=0.01, gamma=0.0, summarise_margin=0.01,
            allow_content_drop=True, keep_min_signs=2,
        )
        signs = [filler(f"F{i}") for i in range(6)]
        decision = policy.decide(signs, available_at=0.0, cursor=0.0, pending=0)

        assert len(decision.signs) >= 2


class TestPassthrough:
    def test_passthrough_never_drops_anything(self) -> None:
        policy = PassthroughPolicy()
        signs = [content(f"C{i}", 5.0) for i in range(10)]
        decision = policy.decide(signs, available_at=0.0, cursor=0.0, pending=0)

        assert decision.mode is Mode.SYNC
        assert len(decision.signs) == 10
        assert decision.dropped == []

    def test_passthrough_still_reports_the_lag(self) -> None:
        """The baseline must measure, or it cannot be compared against."""
        policy = PassthroughPolicy()
        decision = policy.decide([content("A", 5.0)], available_at=0.0, cursor=0.0, pending=0)
        assert decision.projected_lag == pytest.approx(5.0)


def test_decision_is_proactive_not_reactive() -> None:
    """The decision is taken on projected lag, before anything is emitted."""
    policy = ThresholdPolicy(tau_0=1.0, gamma=0.0)
    short = policy.decide([content("A", 0.3)], available_at=0.0, cursor=0.0, pending=0)
    long = policy.decide([content("A", 9.0)], available_at=0.0, cursor=0.0, pending=0)

    assert short.mode is Mode.SYNC
    assert long.mode is not Mode.SYNC
    assert long.projected_lag > short.projected_lag
