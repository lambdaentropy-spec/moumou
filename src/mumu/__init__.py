"""A foundation for latency-aware speech-to-sign-language pipelines.

Temporal synchronisation is treated as a first-class, measurable objective. The
pipeline predicts how long signs take, projects the lag that would result before
committing to output, and adapts.

Every stage is a Protocol with a working baseline behind it, so pieces can be
replaced one at a time and measured. The shipped translator is a lexicon lookup
producing source-language word order (Signed English, not ASL). It is the
baseline to beat, and is labelled as such wherever it appears.

Quick start::

    from mumu import Config, build_pipeline
    from mumu.asr import ScriptedSource
    from mumu.render import ConsoleSink

    pipeline = build_pipeline(Config(), sinks=[ConsoleSink()])
    report = pipeline.run_offline(ScriptedSource.from_jsonl("examples/announcement.jsonl"))
    print(report.summary())
"""

from .config import Config, DurationConfig, PolicyConfig, SegmenterConfig
from .pipeline import Pipeline, RunReport, build_pipeline
from .types import Emission, ScheduledSign, Segment, Sign, SignKind, Word

__version__ = "0.1.0"

__all__ = [
    "Config",
    "DurationConfig",
    "Emission",
    "Pipeline",
    "PolicyConfig",
    "RunReport",
    "ScheduledSign",
    "Segment",
    "SegmenterConfig",
    "Sign",
    "SignKind",
    "Word",
    "build_pipeline",
    "__version__",
]
