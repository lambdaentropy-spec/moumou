"""Translation: source segment to a sequence of signs.

The shipped implementation is a lexicon lookup, the simplest thing that runs. It
produces source-language word order, which is Signed English, not ASL. Dropping
articles and the copula, as the shipped ASL lexicon does, is not translation:
word order and spatial grammar are untouched. It is the baseline a learned model
must beat.

The real work goes behind the `Translator` protocol:

* Closed domain: intent classification plus slot filling over a curated set of
  utterance templates. Tractable now, and the path that ships.
* Open domain: a sequence model trained on aligned data. See `mumu.learn` and
  the Kaggle notebook. Expect data, not architecture, to be the constraint.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .duration import DurationModel
from .lexicon import Lexicon, LexiconEntry
from .types import Segment, Sign, SignKind

__all__ = ["Translator", "LexiconTranslator", "TemplateTranslator"]


@runtime_checkable
class Translator(Protocol):
    def translate(self, segment: Segment) -> list[Sign]: ...


class LexiconTranslator:
    """Word-and-phrase lookup with longest match. The baseline.

    Unknown words become fingerspelling placeholders rather than disappearing.
    Silently dropping unknown input is how a translation system appears to work
    better than it does.
    """

    def __init__(
        self,
        lexicon: Lexicon,
        duration_model: DurationModel,
        fingerspell_unknown: bool = True,
    ) -> None:
        self.lexicon = lexicon
        self.duration_model = duration_model
        self.fingerspell_unknown = fingerspell_unknown
        self.unknown_tokens: dict[str, int] = {}
        """Tally of unmatched tokens. Read this to grow the lexicon."""

    def translate(self, segment: Segment) -> list[Sign]:
        tokens = [w.text.strip(".,;:!?") for w in segment.words]
        tokens = [t for t in tokens if t]

        signs: list[Sign] = []
        i = 0
        while i < len(tokens):
            entry, span = self.lexicon.lookup(tokens, i)
            surface = " ".join(tokens[i : i + span])
            if entry is None:
                self.unknown_tokens[surface.lower()] = (
                    self.unknown_tokens.get(surface.lower(), 0) + 1
                )
                if self.fingerspell_unknown:
                    signs.append(self._fingerspell(surface))
            elif entry.gloss:
                signs.append(self._realise(entry, surface))
            # An empty gloss means "recognised, deliberately not signed":
            # lossless omission at the lexicon level, distinct from the policy
            # dropping signs under time pressure.
            i += span
        return signs

    def _realise(self, entry: LexiconEntry, surface: str) -> Sign:
        duration = (
            entry.duration
            if entry.duration is not None
            else self.duration_model.predict_one(entry.gloss, entry.kind)
        )
        return Sign(
            gloss=entry.gloss,
            duration=duration,
            kind=entry.kind,
            source_word=surface,
        )

    def _fingerspell(self, surface: str) -> Sign:
        """Unknown word: spell it out.

        Fingerspelling costs roughly a fifth of a second per letter, which is
        why unknown words wreck synchronisation. Modelling that cost makes
        lexicon gaps show up in the lag metrics rather than hiding.
        """
        letters = "".join(c for c in surface if c.isalnum())
        return Sign(
            gloss=f"#{letters.upper()}",
            duration=self.duration_model.predict_fingerspell(letters),
            kind=SignKind.CONTENT,
            source_word=surface,
        )

    def report_gaps(self, top: int = 20) -> list[tuple[str, int]]:
        """Most frequent unmatched tokens, commonest first."""
        return sorted(self.unknown_tokens.items(), key=lambda kv: -kv[1])[:top]


class TemplateTranslator:
    """Slot for the closed-domain path.

    Sketch of the intended shape, left unimplemented because the templates are
    domain decisions that must come from the domain and its users:

    1. Classify the segment into one of N known utterance intents.
    2. Extract slots (time, platform, destination, delay in minutes).
    3. Emit the pre-validated sign sequence for that intent, filling slots from a
       small closed lexicon of numbers, times and place names.

    Every emitted sequence is then checked by a Deaf signer in advance, so
    output quality depends on routing rather than on the model. It also
    collapses the synchronisation problem, because the full utterance and its
    exact duration are known before emission starts.
    """

    def __init__(self, *_args, **_kwargs) -> None:
        raise NotImplementedError(
            "TemplateTranslator is a slot. Choose a domain, enumerate its "
            "utterances with a Deaf consultant, then implement. See the docstring."
        )

    def translate(self, segment: Segment) -> list[Sign]:  # pragma: no cover
        raise NotImplementedError
