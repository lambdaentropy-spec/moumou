"""Tests for the corpus preparation and validation scripts.

These run the scripts as modules, the same way you would from a shell, so the
tests cover the actual entry points rather than a friendlier internal API.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_EAF = ROOT / "examples" / "sample.eaf"
SAMPLE_ASLLRP = ROOT / "examples" / "sample.asllrp.xml"


def _load(name: str):
    """Import a script from scripts/ as a module."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


prepare = _load("prepare_dataset")
validate = _load("validate_dataset")


class TestElanParsing:
    def test_sample_file_is_well_formed(self) -> None:
        """Guards against XML that only looks valid.

        Double hyphens are illegal inside XML comments, which is an easy way to
        produce a file that reads fine and does not parse.
        """
        tiers = dict(prepare.list_tiers(SAMPLE_EAF))
        assert tiers == {"GLOSS": 6, "TRADUCTION": 2}

    def test_times_convert_from_milliseconds(self) -> None:
        source = prepare.parse_eaf(SAMPLE_EAF, "GLOSS", "TRADUCTION")
        first = source.signs[0]

        assert first.value == "TRAIN"
        assert first.start == pytest.approx(0.5)
        assert first.end == pytest.approx(1.05)
        assert first.duration == pytest.approx(0.55)

    def test_signs_are_ordered(self) -> None:
        source = prepare.parse_eaf(SAMPLE_EAF, "GLOSS", None)
        starts = [a.start for a in source.signs]
        assert starts == sorted(starts)

    def test_missing_tier_lists_what_is_available(self) -> None:
        with pytest.raises(KeyError, match="TRADUCTION"):
            prepare.parse_eaf(SAMPLE_EAF, "NOPE", None)

    def test_referring_annotations_inherit_parent_timing(self, tmp_path: Path) -> None:
        eaf = tmp_path / "ref.eaf"
        eaf.write_text(
            """<?xml version="1.0" encoding="UTF-8"?>
<ANNOTATION_DOCUMENT>
  <TIME_ORDER>
    <TIME_SLOT TIME_SLOT_ID="t1" TIME_VALUE="1000"/>
    <TIME_SLOT TIME_SLOT_ID="t2" TIME_VALUE="1600"/>
  </TIME_ORDER>
  <TIER TIER_ID="SEG">
    <ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="p1"
      TIME_SLOT_REF1="t1" TIME_SLOT_REF2="t2">
      <ANNOTATION_VALUE>unit</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION>
  </TIER>
  <TIER TIER_ID="GLOSS">
    <ANNOTATION><REF_ANNOTATION ANNOTATION_ID="c1" ANNOTATION_REF="p1">
      <ANNOTATION_VALUE>MAISON</ANNOTATION_VALUE></REF_ANNOTATION></ANNOTATION>
  </TIER>
</ANNOTATION_DOCUMENT>
""",
            encoding="utf-8",
        )
        source = prepare.parse_eaf(eaf, "GLOSS", None)

        assert len(source.signs) == 1
        assert source.signs[0].value == "MAISON"
        assert source.signs[0].duration == pytest.approx(0.6)


class TestAsllrpParsing:
    """ASLLRP / NCSLGR SignStream XML.

    The attribute *spelling* in real exports is not pinned down by the published
    prose, so the adapter accepts variants. These tests fix the behaviour that
    does not depend on that: field resolution, unit conversion, and the use of
    utterances as the grouping unit.
    """

    def test_sample_file_is_well_formed(self) -> None:
        fields = dict(prepare.list_asllrp_fields(SAMPLE_ASLLRP))
        assert fields == {"main gloss": 6, "English translation": 2, "eye brows": 1}

    def test_gloss_field_resolves_through_the_coding_scheme(self) -> None:
        source = prepare.parse_asllrp(SAMPLE_ASLLRP)
        assert [a.value for a in source.signs] == [
            "TRAIN", "GO-TO", "fs-BOSTON", "LATE", "FIFTEEN", "MINUTE",
        ]

    def test_timecodes_convert_from_milliseconds(self) -> None:
        first = prepare.parse_asllrp(SAMPLE_ASLLRP).signs[0]
        assert first.start == pytest.approx(0.5)
        assert first.end == pytest.approx(1.05)
        assert first.duration == pytest.approx(0.55)

    def test_frame_unit_uses_the_frame_rate(self) -> None:
        source = prepare.parse_asllrp(SAMPLE_ASLLRP, unit="frames", fps=1000.0)
        assert source.signs[0].duration == pytest.approx(0.55)

    def test_field_match_is_case_insensitive_substring(self) -> None:
        """Real field names are prose and vary in capitalisation between releases."""
        assert len(prepare.parse_asllrp(SAMPLE_ASLLRP, gloss_field="MAIN GLOSS").signs) == 6

    def test_translation_becomes_the_speech_track(self) -> None:
        source = prepare.parse_asllrp(SAMPLE_ASLLRP)
        assert len(source.speech) == 2
        assert source.speech[0].value.startswith("The train")
        assert source.speech[0].end == pytest.approx(2.3)

    def test_valueless_annotations_are_skipped(self) -> None:
        """The 'eye brows' track carries a VID and no text; it is not a gloss."""
        source = prepare.parse_asllrp(SAMPLE_ASLLRP)
        assert all(a.value not in {"", "v1"} for a in source.signs)

    def test_unknown_gloss_field_lists_what_is_available(self) -> None:
        with pytest.raises(KeyError, match="main gloss"):
            prepare.parse_asllrp(SAMPLE_ASLLRP, gloss_field="nonexistent")

    def test_utterances_define_the_grouping(self) -> None:
        """An annotator-marked utterance is a better unit than a pause threshold."""
        source = prepare.parse_asllrp(SAMPLE_ASLLRP)
        groups = prepare.group_signs(
            source.signs, source.speech, gap_threshold=0.4, max_length=16, min_length=2
        )
        assert [len(g) for g in groups] == [3, 3]

    def test_end_to_end_produces_segment_level_provenance(self, tmp_path: Path) -> None:
        out = tmp_path / "asl"
        assert prepare.main(
            ["asllrp", str(SAMPLE_ASLLRP), "--out", str(out), "--min-length", "2"]
        ) == 0

        meta = json.loads(out.with_suffix(".meta.json").read_text())
        assert meta["examples"] == 2
        assert "speech-tier segment end" in meta["provenance"]

        rows = [
            json.loads(line)
            for name in ("train", "val")
            for line in out.with_suffix(f".{name}.jsonl").read_text().splitlines()
        ]
        assert len(rows) == 2
        for row in rows:
            assert len(row["glosses"]) == len(row["durations"]) == len(row["available_at"])
            # Availability is the utterance end: the same value across the group.
            assert len(set(row["available_at"])) == 1


class TestCsvParsing:
    def test_reads_and_groups_by_file(self, tmp_path: Path) -> None:
        path = tmp_path / "a.csv"
        path.write_text(
            "file,gloss,start,end\nv1,TRAIN,0.5,1.0\nv1,LYON,1.1,1.7\nv2,MERCI,0.0,0.5\n"
        )
        sources = prepare.parse_csv(path)

        assert len(sources) == 2
        assert sum(len(s.signs) for s in sources) == 3

    def test_millisecond_unit(self, tmp_path: Path) -> None:
        path = tmp_path / "a.csv"
        path.write_text("gloss,start,end\nTRAIN,500,1050\n")
        source = prepare.parse_csv(path, unit="ms")[0]

        assert source.signs[0].duration == pytest.approx(0.55)

    def test_missing_column_is_reported(self, tmp_path: Path) -> None:
        path = tmp_path / "a.csv"
        path.write_text("gloss,start\nTRAIN,0.5\n")
        with pytest.raises(ValueError, match="missing column"):
            prepare.parse_csv(path)


class TestAvailability:
    def test_speech_tier_is_used_when_present(self) -> None:
        group = [prepare.Annotation("A", 0.5, 1.0)]
        speech = [prepare.Annotation("le train", 0.4, 2.6)]
        values, provenance = prepare.availability_for(group, speech, speech_rate=3.0)

        assert values == [2.6]
        assert "speech-tier" in provenance

    def test_synthesis_is_flagged_loudly(self) -> None:
        """Silent guessing is the failure mode this tool exists to avoid."""
        group = [prepare.Annotation("A", 1.0, 1.5), prepare.Annotation("B", 1.6, 2.0)]
        values, provenance = prepare.availability_for(group, [], speech_rate=2.0)

        assert values == [1.0, 1.5]
        assert "NO SPEECH TIER" in provenance


class TestEndToEnd:
    def test_elan_to_jsonl(self, tmp_path: Path) -> None:
        out = tmp_path / "demo"
        code = prepare.main(
            [
                "elan", str(SAMPLE_EAF),
                "--gloss-tier", "GLOSS",
                "--speech-tier", "TRADUCTION",
                "--out", str(out),
                "--min-length", "2",
            ]
        )
        assert code == 0

        train = out.with_suffix(".train.jsonl")
        meta = json.loads(out.with_suffix(".meta.json").read_text())
        assert train.exists()
        assert meta["examples"] == 2
        assert "speech-tier segment end" in meta["provenance"]

        row = json.loads(train.read_text().splitlines()[0])
        assert set(row) >= {"glosses", "durations", "available_at"}
        assert len(row["glosses"]) == len(row["durations"]) == len(row["available_at"])

    def test_output_loads_into_the_training_dataset(self, tmp_path: Path) -> None:
        """The producer and the consumer must agree on the schema."""
        pytest.importorskip("torch")
        from mumu.learn.dataset import DurationDataset

        out = tmp_path / "demo"
        prepare.main(
            ["elan", str(SAMPLE_EAF), "--gloss-tier", "GLOSS",
             "--speech-tier", "TRADUCTION", "--out", str(out), "--min-length", "2"]
        )
        dataset = DurationDataset.from_jsonl(out.with_suffix(".train.jsonl"))

        assert len(dataset) >= 1
        item = dataset[0]
        assert item["gloss_ids"].numel() == item["durations"].numel()


class TestValidator:
    def write(self, tmp_path: Path, rows: list[dict], name: str = "d.jsonl") -> Path:
        path = tmp_path / name
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return path

    def test_accepts_good_data(self, tmp_path: Path) -> None:
        rows = [
            {"glosses": ["A", "B"], "durations": [0.5, 0.7], "available_at": [1.0, 1.4]}
            for _ in range(20)
        ]
        path = self.write(tmp_path, rows)
        report = validate.Report()
        valid = validate.check_schema(validate.load(path, report), path, report)

        assert len(valid) == 20
        assert not report.errors

    def test_rejects_ragged_rows(self, tmp_path: Path) -> None:
        path = self.write(
            tmp_path, [{"glosses": ["A", "B"], "durations": [0.5], "available_at": [1.0, 1.4]}]
        )
        report = validate.Report()
        validate.check_schema(validate.load(path, report), path, report)

        assert any("ragged" in e for e in report.errors)

    def test_rejects_non_positive_duration(self, tmp_path: Path) -> None:
        path = self.write(
            tmp_path, [{"glosses": ["A"], "durations": [0.0], "available_at": [1.0]}]
        )
        report = validate.Report()
        validate.check_schema(validate.load(path, report), path, report)

        assert any("non-positive" in e for e in report.errors)

    def test_catches_constant_durations(self, tmp_path: Path) -> None:
        """Constant targets are unlearnable and look like convergence."""
        rows = [
            {"glosses": ["A", "B"], "durations": [0.5, 0.5], "available_at": [1.0, 1.0]}
            for _ in range(20)
        ]
        report = validate.Report()
        validate.check_distribution([r for r in rows], report)

        assert any("constant" in e for e in report.errors)

    def test_catches_merged_segments(self, tmp_path: Path) -> None:
        """The signature of motion-energy segmentation: implausibly long signs."""
        rows = [
            {"glosses": ["A", "B"], "durations": [4.5, 5.2], "available_at": [1.0, 1.0]}
            for _ in range(20)
        ]
        report = validate.Report()
        validate.check_distribution(rows, report)

        assert any("exceed" in e for e in report.errors)

    def test_flags_synthesised_availability(self) -> None:
        rows = [
            {
                "glosses": ["A", "B", "C"],
                "durations": [0.4, 0.6, 0.5],
                "available_at": [1.0, 1.5, 2.0],
            }
            for _ in range(20)
        ]
        report = validate.Report()
        validate.check_availability(rows, report)

        assert any("uniform" in w for w in report.warnings)

    def test_flags_high_validation_oov(self) -> None:
        train = [{"glosses": ["A"], "durations": [0.5], "available_at": [1.0]}]
        val = [{"glosses": ["Z"], "durations": [0.5], "available_at": [1.0]}]
        report = validate.Report()
        validate.check_split_overlap(train, val, report)

        assert any("unseen in training" in w for w in report.warnings)

    def test_main_propagates_the_warning_exit_code(self, tmp_path: Path) -> None:
        """Regression guard: main() used to squash 2 to 0, which made the
        documented warning exit code unreachable."""
        rows = [
            {"glosses": [f"G{i}"], "durations": [0.5 + i * 0.01], "available_at": [1.0]}
            for i in range(20)
        ]
        path = self.write(tmp_path, rows)

        assert validate.main([str(path)]) == 2
        assert validate.main([str(path), "--strict"]) == 1

    def test_main_returns_zero_on_clean_data(self, tmp_path: Path) -> None:
        import random

        rng = random.Random(0)
        vocab = [
            "TRAIN", "GO-TO", "LATE", "ARRIVE", "PLATFORM",
            "CANCEL", "MINUTE", "THANK-YOU", "SORRY", "ATTENTION",
        ]
        rows = [
            {
                "glosses": rng.sample(vocab, 3),
                "durations": [round(0.4 + rng.random() * 0.5, 3) for _ in range(3)],
                "available_at": [2.3, 2.3, 2.3],
            }
            for _ in range(40)
        ]
        assert validate.main([str(self.write(tmp_path, rows))]) == 0

    def test_exit_codes(self) -> None:
        clean = validate.Report()
        assert clean.exit_code(strict=False) == 0

        warned = validate.Report()
        warned.warn("something")
        assert warned.exit_code(strict=False) == 2
        assert warned.exit_code(strict=True) == 1

        failed = validate.Report()
        failed.error("something")
        assert failed.exit_code(strict=False) == 1
