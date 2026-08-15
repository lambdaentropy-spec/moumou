"""Wiring: source, segmenter, translator, policy, scheduler, sinks.

Every stage is injected, so any one can be swapped for a real implementation
without touching the others. The stages are the commitment, the implementations
are not.

Two run modes:

* `run_offline`: processes the whole transcript and returns the emission
  records. No clock, no waiting, fully deterministic. Use for evaluation and
  parameter sweeps.
* `run_realtime`: drives a `Clock`, honouring the source timeline. Use to drive
  a display, or with a `SimulatedClock` to check the streaming logic against
  the offline result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .asr import SpeechSource
from .clock import Clock, SimulatedClock
from .config import Config
from .duration import DurationModel, HeuristicDurationModel, LearnedDurationModel
from .lexicon import Lexicon
from .render import SignSink
from .segmentation import PauseSegmenter, Segmenter
from .sync.metrics import RunMetrics, compute_metrics
from .sync.policy import PassthroughPolicy, Policy, ThresholdPolicy
from .sync.schedule import SignerTimeline, schedule_signs
from .translation import LexiconTranslator, Translator
from .types import Emission, Segment

__all__ = ["Pipeline", "RunReport", "build_pipeline"]


@dataclass(slots=True)
class RunReport:
    emissions: list[Emission] = field(default_factory=list)
    metrics: RunMetrics = field(default_factory=RunMetrics)
    unknown_tokens: list[tuple[str, int]] = field(default_factory=list)

    def summary(self) -> str:
        out = [self.metrics.summary()]
        if self.unknown_tokens:
            shown = ", ".join(f"{tok}({n})" for tok, n in self.unknown_tokens[:10])
            out.append(f"lexicon gaps        {shown}")
        return "\n".join(out)


class Pipeline:
    def __init__(
        self,
        segmenter: Segmenter,
        translator: Translator,
        policy: Policy,
        sinks: list[SignSink] | None = None,
    ) -> None:
        self.segmenter = segmenter
        self.translator = translator
        self.policy = policy
        self.sinks = sinks or []
        self.timeline = SignerTimeline()

    def process_segment(self, segment: Segment, now: float | None = None) -> Emission:
        """Translate, decide, schedule, and record one segment.

        ``now`` is the instant the decision is taken. It defaults to
        ``segment.source_end``, the moment a real system would have the content
        in hand, so offline and real-time runs agree exactly.

        Measuring queue depth at the scheduler cursor instead of at ``now``
        always yields zero, because nothing is still queued at the moment the
        signer goes free. That silently pins tau at tau_0 and disables the
        adaptive behaviour while everything still appears to run.
        """
        signs = self.translator.translate(segment)
        reference = segment.source_end if now is None else now
        self.timeline.drain_until(reference)
        cursor = self.timeline.cursor
        pending = self.timeline.pending_at(reference)

        decision = self.policy.decide(
            signs=signs,
            available_at=segment.source_end,
            cursor=cursor,
            pending=pending,
        )

        scheduled, new_cursor = schedule_signs(
            decision.signs,
            available_at=segment.source_end,
            cursor=cursor,
            segment_index=segment.index,
        )
        self.timeline.enqueue(scheduled, new_cursor)

        emission = Emission(
            segment_index=segment.index,
            source_text=segment.text,
            source_start=segment.source_start,
            source_end=segment.source_end,
            mode=decision.mode.value,
            reason=decision.reason,
            signs=tuple(scheduled),
            dropped=tuple(decision.dropped),
            tau=decision.tau,
            pending_before=pending,
            projected_lag=decision.projected_lag,
            sync_debt=decision.sync_debt,
        )
        for sink in self.sinks:
            sink.emit(emission)
        return emission

    def run_offline(self, source: SpeechSource) -> RunReport:
        self.timeline.reset()
        emissions = [
            self.process_segment(seg) for seg in self.segmenter.segments(source.words())
        ]
        return self._report(emissions)

    def run_realtime(self, source: SpeechSource, clock: Clock | None = None) -> RunReport:
        """Replay honouring the source timeline.

        With a `SimulatedClock` this is instant and deterministic, and should
        agree with `run_offline`. With a `WallClock` it runs at true speed.
        """
        clock = clock or SimulatedClock()
        self.timeline.reset()
        emissions: list[Emission] = []

        for segment in self.segmenter.segments(source.words()):
            # Cannot act before the segment has finished being spoken.
            wait = segment.source_end - clock.now()
            if wait > 0:
                clock.sleep(wait)
            emissions.append(self.process_segment(segment, now=clock.now()))

        return self._report(emissions)

    def _report(self, emissions: list[Emission]) -> RunReport:
        for sink in self.sinks:
            sink.close()
        gaps: list[tuple[str, int]] = []
        if isinstance(self.translator, LexiconTranslator):
            gaps = self.translator.report_gaps()
        return RunReport(
            emissions=emissions,
            metrics=compute_metrics(emissions),
            unknown_tokens=gaps,
        )


def build_pipeline(
    config: Config,
    sinks: list[SignSink] | None = None,
    root: str = ".",
) -> Pipeline:
    """Construct a pipeline from configuration.

    The one place that knows how the default implementations fit together.
    """
    from pathlib import Path

    base = Path(root)

    duration_model: DurationModel
    if config.duration.checkpoint:
        duration_model = LearnedDurationModel(
            base / config.duration.checkpoint,
            fallback=HeuristicDurationModel(rate_scale=config.duration.rate_scale),
        )
    else:
        duration_model = HeuristicDurationModel(
            per_char=config.duration.per_char,
            fingerspell_per_letter=config.duration.fingerspell_per_letter,
            fingerspell_overhead=config.duration.fingerspell_overhead,
            rate_scale=config.duration.rate_scale,
        )

    lexicon = Lexicon.from_json(base / config.lexicon)

    policy: Policy
    if config.policy.passthrough:
        policy = PassthroughPolicy()
    else:
        policy = ThresholdPolicy(
            tau_0=config.policy.tau_0,
            gamma=config.policy.gamma,
            summarise_margin=config.policy.summarise_margin,
            tau_max=config.policy.tau_max,
            allow_content_drop=config.policy.allow_content_drop,
            min_content_weight=config.policy.min_content_weight,
            keep_min_signs=config.policy.keep_min_signs,
        )

    return Pipeline(
        segmenter=PauseSegmenter(
            pause_threshold=config.segmenter.pause_threshold,
            max_words=config.segmenter.max_words,
            max_duration=config.segmenter.max_duration,
            min_words=config.segmenter.min_words,
        ),
        translator=LexiconTranslator(lexicon, duration_model),
        policy=policy,
        sinks=sinks,
    )
