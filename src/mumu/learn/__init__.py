"""The research slot: training the duration head on a cloud GPU.

Everything in this subpackage needs torch and is expected to run on Kaggle, not
locally. The local pipeline never imports it unless a checkpoint is configured.

The seam is `mumu.learn.contract`: training writes a checkpoint, and
`mumu.duration.LearnedDurationModel` reads it. Nothing else crosses the boundary.
"""

from .contract import CheckpointContract, load_checkpoint, save_checkpoint

__all__ = ["CheckpointContract", "load_checkpoint", "save_checkpoint"]
