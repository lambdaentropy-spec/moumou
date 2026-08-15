"""Evaluation of a run.

The headline number is drift, not mean lag: whether lag is stable or
accumulating. A system sitting steadily at 3.0s is usable; one climbing from
0.5s to 12s over two minutes is not, and both report the same mean.

These metrics are for development feedback. For numbers intended for
publication, run SimulEval and report AL, LAAL and DAL, whose definitions are
standard.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from ..types import Emission

__all__ = ["RunMetrics", "compute_metrics"]


@dataclass(slots=True)
class RunMetrics:
    segments: int = 0
    signs_emitted: int = 0

    mean_lag: float = 0.0
    median_lag: float = 0.0
    p90_lag: float = 0.0
    max_lag: float = 0.0
    final_lag: float = 0.0

    drift_per_minute: float = 0.0
    """Slope of realised lag against source time. The stability number."""

    within_tolerance: float = 0.0
    """Fraction of segments whose realised lag stayed inside tau."""

    mode_counts: dict[str, int] = field(default_factory=dict)

    signs_dropped: int = 0
    content_signs_dropped: int = 0
    """Must be zero unless content dropping was explicitly enabled."""

    total_sync_debt: float = 0.0
    """Accumulated lag the policy was not permitted to shed."""

    speech_duration: float = 0.0
    emission_duration: float = 0.0

    @property
    def compression_ratio(self) -> float:
        """Emitted signs per sign originally translated. Below 1.0 means loss."""
        total = self.signs_emitted + self.signs_dropped
        return self.signs_emitted / total if total else 1.0

    def summary(self) -> str:
        lines = [
            f"segments            {self.segments}",
            f"signs emitted       {self.signs_emitted}  (dropped {self.signs_dropped},"
            f" of which content {self.content_signs_dropped})",
            f"lag  mean/median    {self.mean_lag:6.2f}s / {self.median_lag:.2f}s",
            f"lag  p90/max/final  {self.p90_lag:6.2f}s / {self.max_lag:.2f}s"
            f" / {self.final_lag:.2f}s",
            f"drift               {self.drift_per_minute:+6.2f} s/min"
            f"   {'STABLE' if abs(self.drift_per_minute) < 1.0 else 'ACCUMULATING'}",
            f"within tolerance    {self.within_tolerance * 100:5.1f}%",
            f"compression         {self.compression_ratio * 100:5.1f}% of signs kept",
            f"sync debt           {self.total_sync_debt:6.2f}s",
            f"modes               {self.mode_counts}",
        ]
        if self.content_signs_dropped:
            lines.append(
                f"  WARNING: {self.content_signs_dropped} propositional sign(s) were "
                "removed. The Deaf user received less than the hearing user."
            )
        return "\n".join(lines)


def _slope(xs: list[float], ys: list[float]) -> float:
    """Least-squares slope. Returns 0.0 when undefined."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


def compute_metrics(emissions: list[Emission]) -> RunMetrics:
    m = RunMetrics()
    if not emissions:
        return m

    lags = [e.realised_lag for e in emissions]
    times = [e.source_end for e in emissions]

    m.segments = len(emissions)
    m.signs_emitted = sum(len(e.signs) for e in emissions)
    m.signs_dropped = sum(len(e.dropped) for e in emissions)
    m.content_signs_dropped = sum(len(e.dropped_content) for e in emissions)

    m.mean_lag = statistics.fmean(lags)
    m.median_lag = statistics.median(lags)
    m.max_lag = max(lags)
    m.final_lag = lags[-1]
    ordered = sorted(lags)
    m.p90_lag = ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))]

    m.drift_per_minute = _slope(times, lags) * 60.0
    m.within_tolerance = sum(1 for e in emissions if e.realised_lag <= e.tau) / len(emissions)
    m.total_sync_debt = sum(e.sync_debt for e in emissions)

    for e in emissions:
        m.mode_counts[e.mode] = m.mode_counts.get(e.mode, 0) + 1

    m.speech_duration = max(e.source_end for e in emissions)
    m.emission_duration = max(e.emission_end for e in emissions)
    return m
