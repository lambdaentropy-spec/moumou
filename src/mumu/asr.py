"""Speech sources.

A source yields `Word` objects with timestamps, in order, as they become
available. Without timestamps there is no source timeline and no lag to measure.

The default source replays a scripted transcript: deterministic, no GPU, no
audio, no model. Swapping in a real streaming recogniser changes nothing
downstream.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator, Protocol, runtime_checkable

from .types import Word

__all__ = ["SpeechSource", "ScriptedSource", "StreamingASRSource"]


@runtime_checkable
class SpeechSource(Protocol):
    def words(self) -> Iterator[Word]:
        """Yield recognised words in source order."""
        ...


class ScriptedSource:
    """Replays a timed transcript.

    Accepts JSONL, one object per line::

        {"text": "le", "start": 0.00, "end": 0.18}

    or the compact form, where timings are synthesised from a speaking rate::

        {"text": "le train à destination de Lyon", "start": 0.0, "rate": 3.5}
    """

    def __init__(self, entries: Iterable[Word]) -> None:
        self._entries = list(entries)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "ScriptedSource":
        words: list[Word] = []
        for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            words.extend(cls._expand(obj, path, lineno))
        if not words:
            raise ValueError(f"{path}: no words found")
        return cls(words)

    @staticmethod
    def _expand(obj: dict, path: str | Path, lineno: int) -> list[Word]:
        text = obj.get("text", "").strip()
        if not text:
            return []
        start = float(obj["start"])
        tokens = text.split()

        if "end" in obj and len(tokens) == 1:
            return [Word(tokens[0], start, float(obj["end"]))]

        # Length-weighted split of a span or speaking rate; a real recogniser
        # supplies per-word timings directly.
        if "end" in obj:
            span = float(obj["end"]) - start
        else:
            rate = float(obj.get("rate", 3.0))  # words per second
            span = len(tokens) / rate
        if span <= 0:
            raise ValueError(f"{path}:{lineno}: non-positive span for {text!r}")

        weights = [len(t) + 2 for t in tokens]
        total = sum(weights)
        out: list[Word] = []
        t = start
        for tok, w in zip(tokens, weights):
            d = span * w / total
            out.append(Word(tok, t, t + d))
            t += d
        return out

    def words(self) -> Iterator[Word]:
        yield from self._entries

    def __len__(self) -> int:
        return len(self._entries)


class StreamingASRSource:
    """Adapter slot for a real recogniser.

    Unimplemented on purpose: the choice of recogniser should be made against
    measured latency rather than inherited from a template.

    The contract to satisfy is to yield `Word` objects with source-timeline
    timestamps, promptly, in order, without blocking the pipeline while a
    segment is finalised.

    * Word-level timestamps are required. Segment-level output forces
      interpolation, and the interpolation error lands in the lag measurements.
    * The recogniser's own emission delay is part of end-to-end latency and
      belongs in the budget.
    * An external VAD typically adds 200-600ms. Prefer a model with end-of-turn
      detection built in.
    """

    def __init__(self, *_args, **_kwargs) -> None:
        raise NotImplementedError(
            "StreamingASRSource is a slot, not an implementation. "
            "Develop against ScriptedSource, then implement this against a "
            "recogniser chosen on measured latency. See the class docstring."
        )

    def words(self) -> Iterator[Word]:  # pragma: no cover - unreachable
        raise NotImplementedError
