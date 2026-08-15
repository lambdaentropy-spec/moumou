"""Training data for the duration head.

One JSON object per line::

    {"glosses": ["TRAIN", "GO-TO", "fs-BOSTON"],
     "durations": [0.55, 0.53, 0.65],
     "available_at": [2.30, 2.30, 2.30]}

``durations`` are measured sign articulation times. ``available_at`` are the
source-timeline instants at which each sign's content was spoken. With only
segment-level alignment, repeat the segment end time across its signs, as the
example above does, and record that in the provenance.

``scripts/prepare_dataset.py`` produces this schema. The realistic sources are
ASLLRP / NCSLGR, which ships frame-level gloss start and end times for
continuous ASL and is downloadable today, and Mediapi-RGB, which ships sign
temporal segmentation for 86h of LSF with aligned French subtitles and is
reached through an Ortolang application. How2Sign and YouTube-ASL are only
sentence- or caption-aligned, so they train translation rather than duration.

Do not reconstruct sign boundaries from motion energy. Under coarticulation
adjacent signs run together with no measurable pause, so a motion-threshold
detector segments movement episodes spanning several signs. Durations derived
that way are not sign durations, and every number downstream inherits the error.

The synthetic generator below tests that the training loop runs before data
access exists, and is labelled as such in the checkpoint contract.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

__all__ = ["DurationExample", "DurationDataset", "build_vocab", "collate", "synthesise"]

PAD_ID = 0


@dataclass(slots=True)
class DurationExample:
    glosses: list[str]
    durations: list[float]
    available_at: list[float]

    def __post_init__(self) -> None:
        n = len(self.glosses)
        if not (len(self.durations) == len(self.available_at) == n):
            raise ValueError(
                f"ragged example: {n} glosses, {len(self.durations)} durations, "
                f"{len(self.available_at)} availability stamps"
            )
        if n == 0:
            raise ValueError("empty example")
        if any(d <= 0 for d in self.durations):
            raise ValueError("durations must be strictly positive")


def build_vocab(examples: list[DurationExample], min_count: int = 1) -> dict[str, int]:
    """Gloss to id. Index 0 is reserved for padding and unknown glosses."""
    counts: dict[str, int] = {}
    for ex in examples:
        for g in ex.glosses:
            counts[g] = counts.get(g, 0) + 1
    vocab: dict[str, int] = {}
    for gloss, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if count >= min_count:
            vocab[gloss] = len(vocab) + 1
    return vocab


class DurationDataset(Dataset):
    def __init__(self, examples: list[DurationExample], vocab: dict[str, int]) -> None:
        self.examples = examples
        self.vocab = vocab

    @classmethod
    def from_jsonl(cls, path: str | Path, vocab: dict[str, int] | None = None) -> "DurationDataset":
        examples: list[DurationExample] = []
        for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
                examples.append(
                    DurationExample(
                        glosses=obj["glosses"],
                        durations=[float(d) for d in obj["durations"]],
                        available_at=[float(a) for a in obj["available_at"]],
                    )
                )
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
        if not examples:
            raise ValueError(f"{path}: no examples")
        return cls(examples, vocab or build_vocab(examples))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        ex = self.examples[index]
        return {
            "gloss_ids": torch.tensor(
                [self.vocab.get(g, PAD_ID) for g in ex.glosses], dtype=torch.long
            ),
            "durations": torch.tensor(ex.durations, dtype=torch.float32),
            "available_at": torch.tensor(ex.available_at, dtype=torch.float32),
        }


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Right-pad to the longest example and build the mask.

    An unmasked loss lets padding into the schedule recurrence and into every
    mean.
    """
    longest = max(item["gloss_ids"].numel() for item in batch)
    keys = ("gloss_ids", "durations", "available_at", "mask")
    out: dict[str, list[torch.Tensor]] = {k: [] for k in keys}

    for item in batch:
        n = item["gloss_ids"].numel()
        pad = longest - n
        out["gloss_ids"].append(torch.cat([item["gloss_ids"], torch.zeros(pad, dtype=torch.long)]))
        out["durations"].append(torch.cat([item["durations"], torch.zeros(pad)]))
        # Pad availability with the last real value so the recurrence stays
        # monotonic; the mask stops these positions contributing anyway.
        last = item["available_at"][-1] if n else torch.tensor(0.0)
        out["available_at"].append(torch.cat([item["available_at"], last.repeat(pad)]))
        out["mask"].append(torch.cat([torch.ones(n), torch.zeros(pad)]))

    return {key: torch.stack(values) for key, values in out.items()}


def synthesise(
    count: int = 2000,
    vocab_size: int = 120,
    min_len: int = 4,
    max_len: int = 14,
    seed: int = 0,
) -> list[DurationExample]:
    """Generate examples with a real, learnable structure.

    Smoke test only. This validates that the loop trains and the loss falls. It
    is not sign language data, and a model trained on it is good for nothing
    beyond checking the plumbing.

    Duration depends on a per-gloss latent, on position in the sequence, and on
    whether the previous sign was long. That rule is learnable, so a flat loss
    curve here means a bug in the loop rather than a hard problem.
    """
    rng = random.Random(seed)
    latent = {i: rng.uniform(0.25, 1.1) for i in range(1, vocab_size + 1)}
    glosses = {i: f"G{i:03d}" for i in range(1, vocab_size + 1)}

    examples: list[DurationExample] = []
    for _ in range(count):
        n = rng.randint(min_len, max_len)
        ids = [rng.randint(1, vocab_size) for _ in range(n)]

        durations: list[float] = []
        previous = 0.5
        for position, gid in enumerate(ids):
            base = latent[gid]
            position_factor = 1.0 + 0.02 * position
            carry = 0.15 * (previous - 0.5)
            value = max(0.15, base * position_factor + carry + rng.gauss(0, 0.05))
            durations.append(round(value, 4))
            previous = value

        # Speech runs faster than signing, which is what creates the pressure.
        speech_rate = rng.uniform(0.28, 0.42)
        available_at = [round(0.5 + i * speech_rate, 4) for i in range(n)]

        examples.append(
            DurationExample(
                glosses=[glosses[i] for i in ids],
                durations=durations,
                available_at=available_at,
            )
        )
    return examples
