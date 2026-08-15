"""End-to-end behaviour, including the offline/real-time equivalence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mumu import Config, build_pipeline
from mumu.asr import ScriptedSource
from mumu.clock import SimulatedClock
from mumu.lexicon import Lexicon, LexiconEntry, normalise
from mumu.segmentation import PauseSegmenter
from mumu.types import SignKind, Word

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "announcement.jsonl"


@pytest.fixture
def config() -> Config:
    cfg = Config()
    cfg.lexicon = str(ROOT / "data" / "lexicon.en-asl.json")
    return cfg


class TestScriptedSource:
    def test_explicit_span_is_respected(self) -> None:
        source = ScriptedSource([Word("a", 0.0, 1.0)])
        assert [w.text for w in source.words()] == ["a"]

    def test_rate_expands_into_contiguous_words(self, tmp_path: Path) -> None:
        path = tmp_path / "s.jsonl"
        path.write_text('{"text": "un deux trois", "start": 1.0, "rate": 3.0}\n')
        words = list(ScriptedSource.from_jsonl(path).words())

        assert [w.text for w in words] == ["un", "deux", "trois"]
        assert words[0].start == pytest.approx(1.0)
        assert words[-1].end == pytest.approx(2.0, abs=1e-6)
        for previous, current in zip(words, words[1:]):
            assert current.start == pytest.approx(previous.end)

    def test_comments_and_blank_lines_are_skipped(self, tmp_path: Path) -> None:
        path = tmp_path / "s.jsonl"
        path.write_text('# a comment\n\n{"text": "un", "start": 0.0, "end": 0.5}\n')
        assert len(list(ScriptedSource.from_jsonl(path).words())) == 1

    def test_malformed_json_names_the_line(self, tmp_path: Path) -> None:
        path = tmp_path / "s.jsonl"
        path.write_text('{"text": "ok", "start": 0, "end": 1}\n{not json}\n')
        with pytest.raises(ValueError, match=":2:"):
            ScriptedSource.from_jsonl(path)


class TestSegmenter:
    def test_pause_creates_a_boundary(self) -> None:
        words = [
            Word("a", 0.0, 0.2),
            Word("b", 0.25, 0.45),
            Word("c", 2.0, 2.2),
            Word("d", 2.25, 2.4),
        ]
        segments = list(PauseSegmenter(pause_threshold=0.35, min_words=2).segments(words))

        assert len(segments) == 2
        assert segments[0].text == "a b"
        assert "pause" in segments[0].boundary_reason

    def test_max_words_bounds_latency(self) -> None:
        """Without this cap a speaker who never pauses produces unbounded lag."""
        words = [Word(f"w{i}", i * 0.1, i * 0.1 + 0.09) for i in range(30)]
        segments = list(PauseSegmenter(max_words=5, max_duration=999).segments(words))

        assert all(len(s) <= 5 for s in segments)
        assert len(segments) >= 6

    def test_every_word_survives_segmentation(self) -> None:
        words = [Word(f"w{i}", i * 0.5, i * 0.5 + 0.3) for i in range(11)]
        segments = list(PauseSegmenter().segments(words))
        recovered = [w.text for s in segments for w in s.words]

        assert recovered == [w.text for w in words]


class TestLexicon:
    def test_normalisation_strips_accents_and_case(self) -> None:
        assert normalise("À Destination De") == "a destination de"
        assert normalise("retardé,") == "retarde"

    def test_longest_match_wins(self) -> None:
        lex = Lexicon()
        lex.add("de", LexiconEntry("DE", SignKind.FUNCTION))
        lex.add("a destination de", LexiconEntry("DIRECTION"))

        entry, span = lex.lookup(["a", "destination", "de", "Lyon"], 0)
        assert entry is not None and entry.gloss == "DIRECTION"
        assert span == 3

    def test_unmatched_returns_single_token_step(self) -> None:
        entry, span = Lexicon().lookup(["inconnu"], 0)
        assert entry is None
        assert span == 1


class TestPipeline:
    def test_runs_end_to_end(self, config: Config) -> None:
        report = build_pipeline(config, root=str(ROOT)).run_offline(
            ScriptedSource.from_jsonl(SCRIPT)
        )

        assert report.metrics.segments > 0
        assert report.metrics.signs_emitted > 0
        assert report.emissions[0].source_start == pytest.approx(0.0)

    def test_offline_and_realtime_agree(self, config: Config) -> None:
        """The fast deterministic path must match the clock-driven one, or
        offline evaluation cannot be trusted."""
        offline = build_pipeline(config, root=str(ROOT)).run_offline(
            ScriptedSource.from_jsonl(SCRIPT)
        )
        realtime = build_pipeline(config, root=str(ROOT)).run_realtime(
            ScriptedSource.from_jsonl(SCRIPT), clock=SimulatedClock()
        )

        assert len(offline.emissions) == len(realtime.emissions)
        for a, b in zip(offline.emissions, realtime.emissions):
            assert a.glosses == b.glosses
            assert a.realised_lag == pytest.approx(b.realised_lag)
            assert a.mode == b.mode

    def test_emissions_never_precede_the_speech(self, config: Config) -> None:
        report = build_pipeline(config, root=str(ROOT)).run_offline(
            ScriptedSource.from_jsonl(SCRIPT)
        )
        for emission in report.emissions:
            assert emission.emission_start >= emission.source_end - 1e-9
            assert emission.realised_lag >= 0

    def test_content_is_preserved_by_default(self, config: Config) -> None:
        report = build_pipeline(config, root=str(ROOT)).run_offline(
            ScriptedSource.from_jsonl(SCRIPT)
        )
        assert report.metrics.content_signs_dropped == 0

    def test_content_drop_only_when_enabled(self, config: Config) -> None:
        config.policy.allow_content_drop = True
        config.policy.tau_0 = 0.2
        report = build_pipeline(config, root=str(ROOT)).run_offline(
            ScriptedSource.from_jsonl(SCRIPT)
        )
        assert report.metrics.content_signs_dropped > 0
        assert report.metrics.compression_ratio < 1.0

    def test_queue_depth_is_observed(self, config: Config) -> None:
        """Regression guard: measuring occupancy at the wrong instant yields a
        constant zero, which silently pins tau and disables adaptation."""
        report = build_pipeline(config, root=str(ROOT)).run_offline(
            ScriptedSource.from_jsonl(SCRIPT)
        )
        assert max(e.pending_before for e in report.emissions) > 0
        assert len({e.tau for e in report.emissions}) > 1

    def test_run_is_deterministic(self, config: Config) -> None:
        runs = [
            build_pipeline(config, root=str(ROOT))
            .run_offline(ScriptedSource.from_jsonl(SCRIPT))
            .metrics.mean_lag
            for _ in range(2)
        ]
        assert runs[0] == pytest.approx(runs[1])


class TestMetrics:
    def test_drift_detects_accumulation(self, config: Config) -> None:
        """A word-aligned baseline on faster-than-signing speech must show
        positive drift, the phenomenon the project exists to address."""
        config.policy.passthrough = True
        report = build_pipeline(config, root=str(ROOT)).run_offline(
            ScriptedSource.from_jsonl(SCRIPT)
        )
        assert report.metrics.drift_per_minute > 0
        assert report.metrics.final_lag > report.emissions[0].realised_lag

    def test_summary_flags_content_loss(self, config: Config) -> None:
        config.policy.allow_content_drop = True
        config.policy.tau_0 = 0.2
        report = build_pipeline(config, root=str(ROOT)).run_offline(
            ScriptedSource.from_jsonl(SCRIPT)
        )
        assert "WARNING" in report.metrics.summary()


class TestSinks:
    def test_jsonl_sink_round_trips(self, config: Config, tmp_path: Path) -> None:
        from mumu.render import JsonlSink

        out = tmp_path / "emissions.jsonl"
        pipeline = build_pipeline(config, sinks=[JsonlSink(out)], root=str(ROOT))
        report = pipeline.run_offline(ScriptedSource.from_jsonl(SCRIPT))

        records = [json.loads(line) for line in out.read_text().splitlines()]
        assert len(records) == len(report.emissions)
        assert records[0]["mode"] in {"sync", "compress", "summarise"}
        assert "realised_lag" in records[0]

    def test_clip_library_reports_coverage(self, config: Config, tmp_path: Path) -> None:
        from mumu.render import ClipLibrarySink

        manifest = tmp_path / "clips.json"
        manifest.write_text(json.dumps({"TRAIN": "clips/train.mp4"}))
        sink = ClipLibrarySink(manifest)

        pipeline = build_pipeline(config, sinks=[sink], root=str(ROOT))
        pipeline.run_offline(ScriptedSource.from_jsonl(SCRIPT))

        assert 0.0 < sink.coverage < 1.0
        assert sink.missing
        assert len(sink.playlist) > 0


class TestConfig:
    def test_rejects_unknown_keys(self) -> None:
        with pytest.raises(ValueError, match="unknown config keys"):
            Config.from_dict({"segmenter": {}, "typo_here": 1})

    def test_round_trips_through_json(self, tmp_path: Path) -> None:
        path = tmp_path / "c.json"
        original = Config()
        original.policy.tau_0 = 3.7
        original.to_json(path)

        assert Config.from_json(path).policy.tau_0 == pytest.approx(3.7)


class TestCli:
    def test_shared_flags_are_accepted_on_either_side_of_the_subcommand(self) -> None:
        """--lexicon must survive the subparser, whichever side it is given on.

        argparse copies parent actions by reference, so a plain default on the
        subparser overwrites a value parsed globally.
        """
        from mumu.cli import build_parser

        parser = build_parser()
        before = parser.parse_args(["--lexicon", "L", "compare", "s"])
        after = parser.parse_args(["compare", "s", "--lexicon", "L"])

        assert before.lexicon == "L"
        assert after.lexicon == "L"

    def test_missing_shared_flags_default_to_none(self, tmp_path: Path) -> None:
        from mumu.cli import main

        assert main(["compare", str(tmp_path / "absent.jsonl")]) == 2
