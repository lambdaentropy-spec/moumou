"""Grouping words into translation units.

Translating word-by-word makes lag accumulate, because it forces the output to
follow source word order. Grouping into meaning units lets the target language
reorder, which is mandatory for sign language, where the predicate often cannot
be chosen until its arguments are known.

The segmenter is therefore both a latency and a quality control: longer segments
translate better and arrive later. That trade-off lives in one place so it can
be swept.
"""

from __future__ import annotations

from typing import Iterable, Iterator, Protocol, runtime_checkable

from .types import Segment, Word

__all__ = ["Segmenter", "PauseSegmenter"]

_TERMINALS = frozenset(".!?;:")


@runtime_checkable
class Segmenter(Protocol):
    def segments(self, words: Iterable[Word]) -> Iterator[Segment]: ...


class PauseSegmenter:
    """Cuts on silence, terminal punctuation, or a length cap.

    The length cap is the safety net: without it, a speaker who does not pause
    produces one unbounded segment and latency grows without limit.
    """

    def __init__(
        self,
        pause_threshold: float = 0.35,
        max_words: int = 12,
        max_duration: float = 4.0,
        min_words: int = 2,
    ) -> None:
        """
        Args:
            pause_threshold: silence between words that ends a segment.
            max_words: force a boundary after this many words.
            max_duration: force a boundary after this much speech.
            min_words: never emit a segment shorter than this unless the stream
                ends, to avoid one-word fragments that translate badly.
        """
        self.pause_threshold = pause_threshold
        self.max_words = max_words
        self.max_duration = max_duration
        self.min_words = min_words

    def segments(self, words: Iterable[Word]) -> Iterator[Segment]:
        buf: list[Word] = []
        index = 0
        previous_end: float | None = None

        for word in words:
            gap = 0.0 if previous_end is None else word.start - previous_end

            if buf and gap >= self.pause_threshold and len(buf) >= self.min_words:
                yield Segment(index, tuple(buf), f"pause {gap:.2f}s")
                index += 1
                buf = []

            buf.append(word)
            previous_end = word.end

            reason = self._forced_boundary(buf)
            if reason:
                yield Segment(index, tuple(buf), reason)
                index += 1
                buf = []
                previous_end = word.end

        if buf:
            yield Segment(index, tuple(buf), "end of stream")

    def _forced_boundary(self, buf: list[Word]) -> str | None:
        if len(buf) < self.min_words:
            return None
        last = buf[-1].text
        if last and last[-1] in _TERMINALS:
            return f"punctuation {last[-1]!r}"
        if len(buf) >= self.max_words:
            return f"max words ({self.max_words})"
        span = buf[-1].end - buf[0].start
        if span >= self.max_duration:
            return f"max duration ({self.max_duration}s)"
        return None
