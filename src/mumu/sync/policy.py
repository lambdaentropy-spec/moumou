"""Catch-up policy: deciding what to do when the signer falls behind.

Three properties distinguish this controller:

1. The dynamic tolerance is the single source of truth for both decision
   thresholds, rather than being computed and then ignored in favour of
   unrelated constants.
2. Decisions are proactive. The policy runs before the segment is committed,
   on the lag that would result. Reacting to lag already incurred is one
   segment too late.
3. Dropping propositional content is opt-in and never silent. When the policy
   wants to summarise and is not permitted to, it records the lag it could not
   shed as sync_debt and runs visibly late instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from ..types import Sign, SignKind
from .schedule import project_completion

__all__ = ["Mode", "Decision", "Policy", "ThresholdPolicy", "PassthroughPolicy"]


class Mode(str, Enum):
    SYNC = "sync"
    """Within tolerance. Emit as translated."""

    COMPRESS = "compress"
    """Behind. Remove fillers and transitions. No meaning is lost."""

    SUMMARISE = "summarise"
    """Far behind. Drop lower-weight content. Requires explicit permission."""


@dataclass(frozen=True, slots=True)
class Decision:
    mode: Mode
    signs: list[Sign]
    dropped: list[Sign]
    tau: float
    projected_lag: float
    pending: int
    reason: str
    sync_debt: float = 0.0


@runtime_checkable
class Policy(Protocol):
    def decide(
        self,
        signs: list[Sign],
        available_at: float,
        cursor: float,
        pending: int,
    ) -> Decision: ...


class PassthroughPolicy:
    """Emits everything, always. The baseline the controller must beat."""

    def decide(
        self, signs: list[Sign], available_at: float, cursor: float, pending: int
    ) -> Decision:
        completion = project_completion(
            [s.duration for s in signs], available_at, cursor
        )
        return Decision(
            mode=Mode.SYNC,
            signs=list(signs),
            dropped=[],
            tau=float("inf"),
            projected_lag=completion - available_at,
            pending=pending,
            reason="passthrough baseline",
        )


class ThresholdPolicy:
    """Escalating catch-up driven by a buffer-dependent tolerance.

    Tolerance grows with queue depth as tau = tau_0 + gamma * pending, capped at
    tau_max. A deep queue means the speaker is ahead for reasons the signer
    cannot fix by hurrying, so tolerate more before degrading the output.
    Because pending falls as signs are emitted, tau breathes rather than
    ratcheting upwards.

    Escalation bands:

        projected_lag <= tau                    SYNC
        tau < projected_lag <= tau + margin     COMPRESS
        projected_lag > tau + margin            SUMMARISE, if permitted
    """

    def __init__(
        self,
        tau_0: float = 2.0,
        gamma: float = 0.3,
        summarise_margin: float = 1.5,
        tau_max: float = 8.0,
        allow_content_drop: bool = False,
        min_content_weight: float = 0.5,
        keep_min_signs: int = 2,
    ) -> None:
        """
        Args:
            tau_0: baseline tolerance in seconds. Defaults to 2.0 because
                professional interpreters work with a multi-second ear-voice
                span; sub-second targets force word-order transliteration.
                Measure this on interpreted data before trusting it.
            gamma: seconds of extra tolerance per queued sign.
            summarise_margin: seconds past tau before escalating to SUMMARISE.
            tau_max: ceiling, so a pathological queue cannot disable the
                controller entirely.
            allow_content_drop: permit SUMMARISE to delete propositional content.
            min_content_weight: under SUMMARISE, content signs scoring below
                this are eligible for removal.
            keep_min_signs: never reduce a segment below this many signs.
        """
        self.tau_0 = tau_0
        self.gamma = gamma
        self.summarise_margin = summarise_margin
        self.tau_max = tau_max
        self.allow_content_drop = allow_content_drop
        self.min_content_weight = min_content_weight
        self.keep_min_signs = keep_min_signs

    def tolerance(self, pending: int) -> float:
        return min(self.tau_0 + self.gamma * pending, self.tau_max)

    def decide(
        self, signs: list[Sign], available_at: float, cursor: float, pending: int
    ) -> Decision:
        tau = self.tolerance(pending)

        def projected(candidate: list[Sign]) -> float:
            done = project_completion(
                [s.duration for s in candidate], available_at, cursor
            )
            return done - available_at

        lag_as_is = projected(signs)

        if lag_as_is <= tau:
            return Decision(
                mode=Mode.SYNC,
                signs=list(signs),
                dropped=[],
                tau=tau,
                projected_lag=lag_as_is,
                pending=pending,
                reason=f"projected {lag_as_is:.2f}s within tolerance {tau:.2f}s",
            )

        kept, dropped = self._compress(signs)
        lag_compressed = projected(kept)

        if lag_compressed <= tau + self.summarise_margin or not self.allow_content_drop:
            debt = 0.0
            reason = (
                f"projected {lag_as_is:.2f}s over tolerance {tau:.2f}s; "
                f"dropped {len(dropped)} non-content sign(s) to {lag_compressed:.2f}s"
            )
            if lag_compressed > tau + self.summarise_margin:
                debt = lag_compressed - (tau + self.summarise_margin)
                reason += (
                    f"; still {debt:.2f}s beyond the summarise threshold but "
                    "content dropping is disabled, so running late instead"
                )
            return Decision(
                mode=Mode.COMPRESS,
                signs=kept,
                dropped=dropped,
                tau=tau,
                projected_lag=lag_compressed,
                pending=pending,
                reason=reason,
                sync_debt=debt,
            )

        kept2, dropped2 = self._summarise(kept)
        lag_summarised = projected(kept2)
        return Decision(
            mode=Mode.SUMMARISE,
            signs=kept2,
            dropped=dropped + dropped2,
            tau=tau,
            projected_lag=lag_summarised,
            pending=pending,
            reason=(
                f"projected {lag_as_is:.2f}s far over tolerance {tau:.2f}s; "
                f"compression reached {lag_compressed:.2f}s, summarised to "
                f"{lag_summarised:.2f}s by dropping {len(dropped2)} content sign(s)"
            ),
        )

    def _compress(self, signs: list[Sign]) -> tuple[list[Sign], list[Sign]]:
        """Remove fillers, transitions and immediate repetitions."""
        kept: list[Sign] = []
        dropped: list[Sign] = []
        previous: str | None = None
        for sign in signs:
            if sign.kind.is_droppable:
                dropped.append(sign)
                continue
            if sign.gloss == previous:
                dropped.append(sign)
                continue
            kept.append(sign)
            previous = sign.gloss
        if len(kept) < self.keep_min_signs:
            return list(signs), []
        return kept, dropped

    def _summarise(self, signs: list[Sign]) -> tuple[list[Sign], list[Sign]]:
        """Drop the least informative content signs.

        The scoring is a placeholder. A real implementation needs a trained
        saliency model, evaluated by Deaf users on whether the reduced output
        still answers the question the original did.
        """
        if len(signs) <= self.keep_min_signs:
            return list(signs), []

        scored = [(self._weight(s), i, s) for i, s in enumerate(signs)]
        removable = sorted(
            (t for t in scored if t[0] < self.min_content_weight),
            key=lambda t: t[0],
        )
        budget = len(signs) - self.keep_min_signs
        drop_ids = {id(t[2]) for t in removable[:budget]}

        kept = [s for s in signs if id(s) not in drop_ids]
        dropped = [s for s in signs if id(s) in drop_ids]
        return kept, dropped

    @staticmethod
    def _weight(sign: Sign) -> float:
        """Informativeness proxy. Replace with a learned model."""
        if sign.kind is SignKind.CONTENT:
            return 1.0
        if sign.kind.is_droppable:
            return 0.0
        return 0.4
