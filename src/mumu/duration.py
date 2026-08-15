"""Predicting how long a sign takes to articulate.

This is the quantity the scheduler runs on. Get it wrong and every downstream
lag number is fiction.

* `HeuristicDurationModel`: no dependencies, no data. Exercises the pipeline and
  establishes the baseline a learned model must beat.
* `LearnedDurationModel`: loads a checkpoint trained on Kaggle. See `mumu.learn`
  for the training side and `CheckpointContract` for the format.

Durations are strictly positive by construction everywhere. As an unconstrained
regression output they let the synchronisation loss be minimised by predicting
zero or negative articulation times, a degenerate optimum that trains cleanly
and means nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from .types import SignKind

__all__ = ["DurationModel", "HeuristicDurationModel", "LearnedDurationModel"]

MIN_DURATION = 0.12
"""Floor in seconds. Nothing is articulable faster than this."""

MAX_DURATION = 3.0
"""Ceiling in seconds, to bound the effect of a mispredicting model."""


@runtime_checkable
class DurationModel(Protocol):
    def predict_one(self, gloss: str, kind: SignKind) -> float: ...
    def predict_fingerspell(self, letters: str) -> float: ...
    def predict_sequence(self, glosses: list[str], kinds: list[SignKind]) -> list[float]: ...


class HeuristicDurationModel:
    """Rule-based baseline.

    Duration is a per-kind base plus a small term for gloss length, on the weakly
    supported theory that longer glosses name morphologically heavier signs. Its
    error is measurable, so replacing it with a model trained on real
    segmentation is a concrete, evaluable win.

    Defaults are order-of-magnitude figures consistent with signing rates
    reported in the literature (roughly two signs per second in running
    signing). Measure them on your own data before trusting them.
    """

    BASE: dict[SignKind, float] = {
        SignKind.CONTENT: 0.52,
        SignKind.FUNCTION: 0.34,
        SignKind.TRANSITION: 0.28,
        SignKind.FILLER: 0.22,
    }

    def __init__(
        self,
        base: dict[SignKind, float] | None = None,
        per_char: float = 0.012,
        fingerspell_per_letter: float = 0.21,
        fingerspell_overhead: float = 0.18,
        rate_scale: float = 1.0,
    ) -> None:
        """
        Args:
            base: seconds per sign kind.
            per_char: extra seconds per character of the gloss.
            fingerspell_per_letter: seconds per fingerspelled letter.
            fingerspell_overhead: fixed cost of entering and leaving spelling.
            rate_scale: global multiplier. Below 1.0 models a faster signer.
                This is the honest place to model 'accelerate', as opposed to
                deleting signs.
        """
        self.base = dict(self.BASE if base is None else base)
        self.per_char = per_char
        self.fingerspell_per_letter = fingerspell_per_letter
        self.fingerspell_overhead = fingerspell_overhead
        self.rate_scale = rate_scale

    def _clamp(self, value: float) -> float:
        return max(MIN_DURATION, min(MAX_DURATION, value * self.rate_scale))

    def predict_one(self, gloss: str, kind: SignKind = SignKind.CONTENT) -> float:
        base = self.base.get(kind, self.BASE[SignKind.CONTENT])
        return self._clamp(base + self.per_char * len(gloss))

    def predict_fingerspell(self, letters: str) -> float:
        raw = self.fingerspell_overhead + self.fingerspell_per_letter * len(letters)
        return max(MIN_DURATION, min(MAX_DURATION * 2, raw * self.rate_scale))

    def predict_sequence(self, glosses: list[str], kinds: list[SignKind]) -> list[float]:
        return [self.predict_one(g, k) for g, k in zip(glosses, kinds)]


class LearnedDurationModel:
    """Loads a checkpoint produced by `mumu.learn.train`.

    Requires torch locally. To keep the local machine dependency-free, export
    the trained head to ONNX on Kaggle, or dump the weights to JSON and
    implement the forward pass in pure Python. Neither is done here.
    """

    def __init__(self, checkpoint_path: str | Path, fallback: DurationModel | None = None) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.fallback = fallback or HeuristicDurationModel()
        self._model = None
        self._vocab: dict[str, int] = {}
        self._load()

    def _load(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "LearnedDurationModel needs torch locally. Install the 'learn' "
                "extra, or export the head to ONNX/JSON on Kaggle instead."
            ) from exc

        from .learn.contract import load_checkpoint

        bundle = load_checkpoint(self.checkpoint_path)
        self._model = bundle.model
        self._vocab = bundle.contract.vocab

    def predict_one(self, gloss: str, kind: SignKind = SignKind.CONTENT) -> float:
        if gloss not in self._vocab:
            return self.fallback.predict_one(gloss, kind)
        return self.predict_sequence([gloss], [kind])[0]

    def predict_fingerspell(self, letters: str) -> float:
        return self.fallback.predict_fingerspell(letters)

    def predict_sequence(self, glosses: list[str], kinds: list[SignKind]) -> list[float]:
        import torch

        assert self._model is not None
        ids = [self._vocab.get(g, 0) for g in glosses]
        with torch.no_grad():
            out = self._model(torch.tensor([ids], dtype=torch.long))
        values = out.squeeze(0).tolist()
        return [max(MIN_DURATION, min(MAX_DURATION, float(v))) for v in values]
