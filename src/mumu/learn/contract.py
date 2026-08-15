"""The checkpoint contract between Kaggle and this machine.

Training happens on a cloud GPU; inference happens locally. The two sides only
agree on what is written here, so this module is the seam. It imports torch
lazily so the local pipeline can read metadata without torch installed.

A checkpoint is a single ``.pt`` file containing:

* ``contract``: a plain dict of this dataclass; vocabulary and hyperparameters
* ``state_dict``: the model weights
* ``metrics``: whatever the training run measured, for provenance

Version the contract. A checkpoint that silently disagrees with the code loading
it produces confident wrong durations, which is worse than a crash.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["CheckpointContract", "LoadedModel", "save_checkpoint", "load_checkpoint"]

CONTRACT_VERSION = 1


@dataclass(slots=True)
class CheckpointContract:
    version: int = CONTRACT_VERSION
    vocab: dict[str, int] = field(default_factory=dict)
    """Gloss to embedding index. Index 0 is reserved for unknown."""

    embed_dim: int = 64
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.1

    min_duration: float = 0.12
    max_duration: float = 3.0

    trained_on: str = "unspecified"
    """Which corpus, which split, how the durations were obtained.

    'synthetic smoke test' is a legitimate value and is better than a
    checkpoint nobody can trace.
    """

    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CheckpointContract":
        version = raw.get("version", 0)
        if version != CONTRACT_VERSION:
            raise ValueError(
                f"checkpoint contract version {version} does not match "
                f"{CONTRACT_VERSION} expected by this code. Retrain or migrate; "
                "do not load it anyway."
            )
        known = {f for f in cls.__slots__}
        return cls(**{k: v for k, v in raw.items() if k in known})


@dataclass(slots=True)
class LoadedModel:
    model: Any
    contract: CheckpointContract
    metrics: dict[str, Any] = field(default_factory=dict)


def save_checkpoint(
    path: str | Path,
    model: Any,
    contract: CheckpointContract,
    metrics: dict[str, Any] | None = None,
) -> None:
    import torch

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "contract": contract.to_dict(),
            "state_dict": model.state_dict(),
            "metrics": metrics or {},
        },
        out,
    )


def load_checkpoint(path: str | Path) -> LoadedModel:
    import torch

    from .model import DurationHead

    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    contract = CheckpointContract.from_dict(blob["contract"])
    model = DurationHead(
        vocab_size=len(contract.vocab) + 1,
        embed_dim=contract.embed_dim,
        hidden_dim=contract.hidden_dim,
        num_layers=contract.num_layers,
        dropout=contract.dropout,
        min_duration=contract.min_duration,
        max_duration=contract.max_duration,
    )
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return LoadedModel(model=model, contract=contract, metrics=blob.get("metrics", {}))
