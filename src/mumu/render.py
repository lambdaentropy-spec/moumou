"""Output sinks: what actually shows a sign to a user.

The output channel is the largest single unknown in the project, and it
determines what a "sign" is downstream:

* Clip library: pre-recorded video of a Deaf signer, one clip per entry,
  spliced at playback. Human quality, zero generation latency, bounded to the
  clips filmed. The only option that ships today.
* Avatar driven by pose sequences. Flexible, and currently rejected by much of
  the Deaf community on quality grounds; see the WFD/WASLI statement.
* Generative model producing pose or video. Active research, seconds per clip
  offline, not real-time.

The sinks here cover development and the clip-library path. `emit` is called
once per segment, after scheduling, with the full decision record.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, TextIO, runtime_checkable

from .types import Emission

__all__ = ["SignSink", "ConsoleSink", "JsonlSink", "ClipLibrarySink", "MultiSink"]


@runtime_checkable
class SignSink(Protocol):
    def emit(self, emission: Emission) -> None: ...
    def close(self) -> None: ...


class ConsoleSink:
    """Human-readable timeline. The main development feedback loop."""

    MARKS = {"sync": " ", "compress": "~", "summarise": "!"}

    def __init__(self, stream: TextIO | None = None, show_signs: bool = True) -> None:
        import sys

        self.stream = stream or sys.stdout
        self.show_signs = show_signs
        self._printed_header = False

    def _header(self) -> None:
        if self._printed_header:
            return
        self.stream.write(
            f"\n{'src span':>16}  {'emit span':>16}  {'lag':>6}  {'tau':>5}  {'q':>3}  mode\n\n"
        )
        self._printed_header = True

    def emit(self, emission: Emission) -> None:
        self._header()
        mark = self.MARKS.get(emission.mode, "?")
        self.stream.write(
            f"{emission.source_start:7.2f}-{emission.source_end:<7.2f}  "
            f"{emission.emission_start:7.2f}-{emission.emission_end:<7.2f}  "
            f"{emission.realised_lag:5.2f}s  "
            f"{emission.tau:4.2f}s  "
            f"{emission.pending_before:3d}  "
            f"{mark}{emission.mode}\n"
        )
        self.stream.write(f"{'':>16}  src: {emission.source_text}\n")
        if self.show_signs:
            self.stream.write(f"{'':>16}  sgn: {' '.join(emission.glosses) or '(nothing)'}\n")
        if emission.dropped:
            content = emission.dropped_content
            flag = "  [CONTENT LOST]" if content else ""
            self.stream.write(
                f"{'':>16}  cut: {' '.join(s.gloss for s in emission.dropped)}{flag}\n"
            )
        if emission.sync_debt > 0:
            self.stream.write(
                f"{'':>16}  debt: {emission.sync_debt:.2f}s not shed (content drop disabled)\n"
            )

    def close(self) -> None:
        self.stream.flush()


class JsonlSink:
    """One JSON object per emission. Feed this to analysis notebooks."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8")

    def emit(self, emission: Emission) -> None:
        record = {
            "segment": emission.segment_index,
            "source_text": emission.source_text,
            "source_start": round(emission.source_start, 4),
            "source_end": round(emission.source_end, 4),
            "emission_start": round(emission.emission_start, 4),
            "emission_end": round(emission.emission_end, 4),
            "realised_lag": round(emission.realised_lag, 4),
            "projected_lag": round(emission.projected_lag, 4),
            "tau": round(emission.tau, 4),
            "pending_before": emission.pending_before,
            "mode": emission.mode,
            "reason": emission.reason,
            "sync_debt": round(emission.sync_debt, 4),
            "signs": [
                {
                    "gloss": s.sign.gloss,
                    "kind": s.sign.kind.value,
                    "start": round(s.start, 4),
                    "end": round(s.end, 4),
                    "duration": round(s.sign.duration, 4),
                    "lag_start": round(s.lag_start, 4),
                    "lag_end": round(s.lag_end, 4),
                }
                for s in emission.signs
            ],
            "dropped": [
                {"gloss": s.gloss, "kind": s.kind.value, "content": not s.kind.is_droppable}
                for s in emission.dropped
            ],
        }
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def close(self) -> None:
        self._fh.close()


class ClipLibrarySink:
    """Resolves glosses to video clips. The closed-domain production path.

    Does not play anything; playback is platform work. It reports coverage,
    which is the metric that says whether the clip library is ready to ship. A
    gloss with no clip is a hole the user will see.

    Manifest format, JSON::

        {"TRAIN": "clips/train.mp4", "PLATFORM": "clips/platform.mp4"}
    """

    def __init__(self, manifest_path: str | Path, strict: bool = False) -> None:
        self.manifest: dict[str, str] = json.loads(
            Path(manifest_path).read_text(encoding="utf-8")
        )
        self.strict = strict
        self.playlist: list[tuple[float, float, str, str]] = []
        """(start, end, gloss, clip_path_or_empty) in emission order."""
        self.missing: dict[str, int] = {}

    def emit(self, emission: Emission) -> None:
        for scheduled in emission.signs:
            gloss = scheduled.sign.gloss
            clip = self.manifest.get(gloss, "")
            if not clip:
                self.missing[gloss] = self.missing.get(gloss, 0) + 1
                if self.strict:
                    raise KeyError(f"no clip for gloss {gloss!r}")
            self.playlist.append((scheduled.start, scheduled.end, gloss, clip))

    @property
    def coverage(self) -> float:
        total = len(self.playlist)
        if not total:
            return 1.0
        return sum(1 for *_x, clip in self.playlist if clip) / total

    def close(self) -> None:
        pass


class MultiSink:
    """Fan out to several sinks."""

    def __init__(self, *sinks: SignSink) -> None:
        self.sinks = list(sinks)

    def emit(self, emission: Emission) -> None:
        for sink in self.sinks:
            sink.emit(emission)

    def close(self) -> None:
        for sink in self.sinks:
            sink.close()
