"""The lexicon: spoken-language surface forms to sign glosses.

Language-neutral by construction. The mapping lives in JSON, so the same code
serves English/ASL (``data/lexicon.en-asl.json``, the default) and French/LSF
(``data/lexicon.fr-lsf.json``).

A gloss is not a sign. It is an ASCII label used to refer to a sign, and it
discards the spatial and non-manual layers that carry much of a signed
language's grammar. Treating glosses as the target representation is a known
limitation of this family of systems.

An entry with an empty gloss means "recognised, deliberately not signed": the
English copula and articles have no ASL equivalent, and inventing signs for them
would produce Signed English rather than ASL.

A lexicon should be built with a Deaf consultant in the target language. The
sample data shipped here is scaffolding for testing the machinery and is
validated neither as ASL nor as LSF.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .types import SignKind

__all__ = ["LexiconEntry", "Lexicon", "normalise"]


def normalise(text: str) -> str:
    """Lowercase, strip accents and punctuation, for lookup only.

    Accents are stripped for matching robustness against recogniser output; the
    original surface form is always preserved on the `Sign` for traceability.
    """
    text = text.lower().strip()
    text = "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )
    return "".join(c for c in text if c.isalnum() or c.isspace() or c == "-").strip()


@dataclass(frozen=True, slots=True)
class LexiconEntry:
    gloss: str
    kind: SignKind = SignKind.CONTENT
    duration: float | None = None
    """Measured articulation time in seconds, if known. None means 'estimate it'."""
    notes: str = ""


class Lexicon:
    """Longest-match word-sequence to gloss mapping.

    Multi-word entries matter: 'ladies and gentlemen' is one address sign, not
    three, and 'a destination de' is one directional sign, not three. Getting
    this wrong inflates the sign count and therefore the predicted lag.
    """

    def __init__(self, entries: dict[str, LexiconEntry] | None = None) -> None:
        self._entries: dict[str, LexiconEntry] = {}
        self._max_span = 1
        for phrase, entry in (entries or {}).items():
            self.add(phrase, entry)

    def add(self, phrase: str, entry: LexiconEntry) -> None:
        key = normalise(phrase)
        if not key:
            raise ValueError(f"empty lexicon key for gloss {entry.gloss!r}")
        self._entries[key] = entry
        self._max_span = max(self._max_span, len(key.split()))

    @classmethod
    def from_json(cls, path: str | Path) -> "Lexicon":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        lex = cls()
        for phrase, value in raw.get("entries", {}).items():
            if isinstance(value, str):
                lex.add(phrase, LexiconEntry(gloss=value))
                continue
            lex.add(
                phrase,
                LexiconEntry(
                    gloss=value["gloss"],
                    kind=SignKind(value.get("kind", "content")),
                    duration=value.get("duration"),
                    notes=value.get("notes", ""),
                ),
            )
        return lex

    def lookup(self, tokens: list[str], position: int) -> tuple[LexiconEntry | None, int]:
        """Longest match starting at ``position``.

        Returns ``(entry, tokens_consumed)``. ``(None, 1)`` when nothing matches.
        """
        limit = min(self._max_span, len(tokens) - position)
        for span in range(limit, 0, -1):
            key = normalise(" ".join(tokens[position : position + span]))
            entry = self._entries.get(key)
            if entry is not None:
                return entry, span
        return None, 1

    @property
    def size(self) -> int:
        return len(self._entries)

    def glosses(self) -> set[str]:
        return {e.gloss for e in self._entries.values()}

    def coverage(self, tokens: list[str]) -> float:
        """Fraction of tokens this lexicon can map. A key product metric.

        In a closed domain, coverage below ~95% means the domain is not actually
        closed and you should narrow it further before building anything else.
        """
        if not tokens:
            return 1.0
        covered = 0
        i = 0
        while i < len(tokens):
            entry, span = self.lookup(tokens, i)
            if entry is not None:
                covered += span
            i += span
        return covered / len(tokens)
