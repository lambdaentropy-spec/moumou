"""Configuration.

Plain dataclasses plus JSON, so the core stays dependency-free. Every tunable
number in the system lives here, because the honest status of most of them is
"guessed, needs measuring" and they should be easy to sweep.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["SegmenterConfig", "DurationConfig", "PolicyConfig", "Config"]


@dataclass(slots=True)
class SegmenterConfig:
    pause_threshold: float = 0.35
    max_words: int = 12
    max_duration: float = 4.0
    min_words: int = 2


@dataclass(slots=True)
class DurationConfig:
    per_char: float = 0.012
    fingerspell_per_letter: float = 0.21
    fingerspell_overhead: float = 0.18
    rate_scale: float = 1.0
    checkpoint: str | None = None
    """Path to a trained duration head. None uses the heuristic baseline."""


@dataclass(slots=True)
class PolicyConfig:
    tau_0: float = 2.0
    gamma: float = 0.3
    summarise_margin: float = 1.5
    tau_max: float = 8.0
    allow_content_drop: bool = False
    min_content_weight: float = 0.5
    keep_min_signs: int = 2
    passthrough: bool = False
    """Bypass the controller entirely. Use to produce the baseline run."""


@dataclass(slots=True)
class Config:
    segmenter: SegmenterConfig = field(default_factory=SegmenterConfig)
    duration: DurationConfig = field(default_factory=DurationConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    lexicon: str = "data/lexicon.en-asl.json"

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        unknown = set(raw) - {"segmenter", "duration", "policy", "lexicon"}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(
            segmenter=SegmenterConfig(**raw.get("segmenter", {})),
            duration=DurationConfig(**raw.get("duration", {})),
            policy=PolicyConfig(**raw.get("policy", {})),
            lexicon=raw.get("lexicon", "data/lexicon.en-asl.json"),
        )

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
