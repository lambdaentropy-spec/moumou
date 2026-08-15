#!/usr/bin/env python3
"""Turn annotated sign language corpora into duration-training JSONL.

Produces the schema consumed by `mumu.learn.dataset`. Stdlib only, so it runs
anywhere including a Kaggle CPU session.

Input adapters:

``elan``    ELAN ``.eaf`` annotation files. The standard format for sign
            language corpora, shipped by Dicta-Sign-LSF, Mediapi and most
            academic corpora.
``asllrp``  ASLLRP / NCSLGR XML, as exported from SignStream. Continuous ASL
            with frame-level gloss start and end times, which is the per-sign
            duration ground truth this project needs.
``csv``     Generic ``gloss,start,end`` with an optional ``file`` column.

The inspection subcommands ``tiers`` (ELAN) and ``fields`` (ASLLRP) print the
structure of an unfamiliar file. Run them first; names vary between corpora.

Output is JSONL matching `mumu.learn.dataset.DurationExample`::

    {"glosses": [...], "durations": [...], "available_at": [...]}

Usage::

    python scripts/prepare_dataset.py elan corpora/*.eaf \\
        --gloss-tier GLOSS --speech-tier TRANSLATION \\
        --out data/processed/asl

    python scripts/prepare_dataset.py csv annotations.csv --out data/processed/asl

Writes ``<out>.train.jsonl``, ``<out>.val.jsonl`` and ``<out>.meta.json``.

``available_at`` records when each sign's content was spoken. Three cases, in
descending order of trustworthiness:

1. A speech or translation tier exists (``--speech-tier``). Its annotation end
   times are used directly. The only fully grounded option, and what interpreted
   corpora provide.
2. Sign-native content with no speech track. Availability is synthesised from an
   assumed speaking rate, and every lag number downstream inherits that
   assumption. Recorded in the metadata, with a warning printed.
3. Segment-level alignment only. The segment end time is repeated across its
   signs, and recorded as such.

``provenance`` in the metadata always states which case applied.
"""

from __future__ import annotations

import argparse
import csv as csv_module
import json
import random
import statistics
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

@dataclass(slots=True)
class Annotation:
    """One timed annotation on one tier. Times in seconds."""

    value: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(slots=True)
class SourceFile:
    name: str
    signs: list[Annotation] = field(default_factory=list)
    speech: list[Annotation] = field(default_factory=list)


def parse_eaf(path: Path, gloss_tier: str, speech_tier: str | None) -> SourceFile:
    """Parse an ELAN ``.eaf`` file.

    Handles ``ALIGNABLE_ANNOTATION`` (time-aligned) directly. ``REF_ANNOTATION``
    entries, which inherit timing from a parent tier, are resolved one level up.
    That covers the common case of a gloss tier referencing a segmentation tier.
    """
    tree = ET.parse(path)
    root = tree.getroot()

    # TIME_VALUE is in milliseconds.
    slots: dict[str, float] = {}
    order = root.find("TIME_ORDER")
    if order is not None:
        for slot in order.findall("TIME_SLOT"):
            slot_id = slot.get("TIME_SLOT_ID")
            value = slot.get("TIME_VALUE")
            if slot_id and value is not None:
                slots[slot_id] = int(value) / 1000.0

    aligned: dict[str, Annotation] = {}
    referring: list[tuple[str, str, str]] = []  # (tier_id, ref_annotation_id, value)
    tiers: dict[str, list[Annotation]] = {}

    for tier in root.findall("TIER"):
        tier_id = tier.get("TIER_ID", "")
        collected: list[Annotation] = []

        for annotation in tier.findall("ANNOTATION"):
            alignable = annotation.find("ALIGNABLE_ANNOTATION")
            if alignable is not None:
                ref1 = alignable.get("TIME_SLOT_REF1")
                ref2 = alignable.get("TIME_SLOT_REF2")
                node = alignable.find("ANNOTATION_VALUE")
                text = (node.text or "").strip() if node is not None else ""
                if ref1 in slots and ref2 in slots and text:
                    item = Annotation(text, slots[ref1], slots[ref2])
                    collected.append(item)
                    annotation_id = alignable.get("ANNOTATION_ID")
                    if annotation_id:
                        aligned[annotation_id] = item
                continue

            reference = annotation.find("REF_ANNOTATION")
            if reference is not None:
                node = reference.find("ANNOTATION_VALUE")
                text = (node.text or "").strip() if node is not None else ""
                parent = reference.get("ANNOTATION_REF")
                if parent and text:
                    referring.append((tier_id, parent, text))

        tiers[tier_id] = collected

    # Resolve referring annotations against their aligned parents.
    for tier_id, parent_id, text in referring:
        parent = aligned.get(parent_id)
        if parent is not None:
            tiers.setdefault(tier_id, []).append(Annotation(text, parent.start, parent.end))

    available = sorted(tiers)
    if gloss_tier not in tiers:
        raise KeyError(
            f"{path.name}: no tier named {gloss_tier!r}. Available tiers: {available}"
        )

    source = SourceFile(name=path.name)
    source.signs = sorted(tiers[gloss_tier], key=lambda a: a.start)

    if speech_tier:
        if speech_tier not in tiers:
            raise KeyError(
                f"{path.name}: no tier named {speech_tier!r}. Available tiers: {available}"
            )
        source.speech = sorted(tiers[speech_tier], key=lambda a: a.start)

    return source


def list_tiers(path: Path) -> list[tuple[str, int]]:
    """Tier names and annotation counts. Run this first on an unfamiliar corpus."""
    root = ET.parse(path).getroot()
    out = []
    for tier in root.findall("TIER"):
        count = len(tier.findall("ANNOTATION"))
        out.append((tier.get("TIER_ID", "?"), count))
    return out


# ASLLRP / NCSLGR SignStream XML. Structure per the format documentation at
# https://www.bu.edu/asllrp/ncslgr-for-download/download-info.html :
# CODING-SCHEME holds field definitions (FIELD with an id and a name;
# enumerated fields carry VALUE children), MEDIA-FILES the referenced videos,
# and UTTERANCES nests UTTERANCE, SEGMENT, TRACK, A. TRACK@FID points at a
# coding-scheme field; each A carries a start, an end, and either literal text
# or a VID referencing an enumerated value. Times are QuickTime timecodes in
# milliseconds, hence --unit ms by default.
#
# Attribute spelling is not pinned down by the published prose, so each lookup
# accepts the plausible variants. The `fields` subcommand shows what a real file
# uses, and --start-attr / --end-attr override.

_START_ATTRS = ("S", "START", "BEGIN", "START-TIME", "START_TIME", "STARTTIME")
_END_ATTRS = ("E", "END", "STOP", "END-TIME", "END_TIME", "ENDTIME")
_ID_ATTRS = ("ID", "FID", "VID", "NAME")


def _tag(element: ET.Element) -> str:
    """Local tag name, namespace-stripped and normalised for comparison."""
    return element.tag.split("}")[-1].replace("_", "-").upper()


def _attr(element: ET.Element, *names: str) -> str | None:
    """First matching attribute, tolerant of case and of - vs _."""
    lookup = {k.replace("_", "-").upper(): v for k, v in element.attrib.items()}
    for name in names:
        value = lookup.get(name.replace("_", "-").upper())
        if value is not None:
            return value
    return None


def _time(
    element: ET.Element, extra_start: str | None, extra_end: str | None
) -> tuple[float, float] | None:
    starts = (extra_start,) + _START_ATTRS if extra_start else _START_ATTRS
    ends = (extra_end,) + _END_ATTRS if extra_end else _END_ATTRS
    raw_start, raw_end = _attr(element, *starts), _attr(element, *ends)
    if raw_start is None or raw_end is None:
        return None
    try:
        return float(raw_start), float(raw_end)
    except ValueError:
        return None


def _coding_scheme(root: ET.Element) -> dict[str, str]:
    """Map field id to field name, so tracks can be selected by name."""
    names: dict[str, str] = {}
    for element in root.iter():
        if _tag(element) not in {"FIELD", "CODING-SCHEME-FIELD"}:
            continue
        field_id = _attr(element, "ID", "FID")
        label = _attr(element, "NAME", "LABEL")
        if label is None:
            child = element.find("NAME")
            label = (child.text or "").strip() if child is not None else None
        if field_id and label:
            names[field_id] = label
    return names


def _text_of(element: ET.Element) -> str:
    """Annotation text, whether inline or in a child element."""
    if element.text and element.text.strip():
        return element.text.strip()
    for child in element:
        if child.text and child.text.strip():
            return child.text.strip()
    return ""


def _matches(field_name: str | None, wanted: str) -> bool:
    """Field selection is substring, case-insensitive.

    Real field names are prose ("main gloss", "English translation") and differ
    in capitalisation between corpus releases.
    """
    return field_name is not None and wanted.lower() in field_name.lower()


def _iter_tracks(root: ET.Element):
    """Yield (utterance, track) pairs, flattening the intervening segments."""
    for utterance in root.iter():
        if _tag(utterance) != "UTTERANCE":
            continue
        for track in utterance.iter():
            if _tag(track) == "TRACK":
                yield utterance, track


def parse_asllrp(
    path: Path,
    gloss_field: str = "main gloss",
    translation_field: str | None = "translation",
    unit: str = "ms",
    fps: float = 30.0,
    start_attr: str | None = None,
    end_attr: str | None = None,
) -> SourceFile:
    """Parse an ASLLRP / NCSLGR SignStream XML export.

    Utterances become the grouping unit. An utterance is an annotator-marked
    unit of discourse, so the resulting sequences are linguistically motivated
    rather than derived from a silence threshold.
    """
    root = ET.parse(path).getroot()
    scale = {"ms": 0.001, "s": 1.0, "frames": 1.0 / fps}[unit]

    fields = _coding_scheme(root)
    source = SourceFile(name=path.name)
    seen_fields: set[str] = set()

    for utterance, track in _iter_tracks(root):
        field_id = _attr(track, "FID", "FIELD", "ID")
        name = fields.get(field_id or "", field_id)
        if name:
            seen_fields.add(name)

        annotations: list[Annotation] = []
        for item in track:
            if _tag(item) != "A":
                continue
            span = _time(item, start_attr, end_attr)
            text = _text_of(item)
            if span is None or not text:
                continue
            start, end = span[0] * scale, span[1] * scale
            if end > start:
                annotations.append(Annotation(text, start, end))

        if not annotations:
            continue
        if _matches(name, gloss_field):
            source.signs.extend(annotations)
        elif translation_field and _matches(name, translation_field):
            # The English translation is aligned to the utterance, not to
            # individual words, so it gives segment-level availability only.
            source.speech.append(
                Annotation(
                    " ".join(a.value for a in annotations),
                    min(a.start for a in annotations),
                    max(a.end for a in annotations),
                )
            )

    if not source.signs:
        raise KeyError(
            f"{path.name}: no track matched gloss field {gloss_field!r}. "
            f"Fields present: {sorted(seen_fields)}"
        )

    source.signs.sort(key=lambda a: a.start)
    source.speech.sort(key=lambda a: a.start)
    return source


def list_asllrp_fields(path: Path) -> list[tuple[str, int]]:
    """Field names and annotation counts. Run this before choosing --gloss-field."""
    root = ET.parse(path).getroot()
    fields = _coding_scheme(root)
    counts: dict[str, int] = {}
    for _, track in _iter_tracks(root):
        field_id = _attr(track, "FID", "FIELD", "ID")
        name = fields.get(field_id or "", f"<unnamed fid={field_id}>")
        counts[name] = counts.get(name, 0) + sum(1 for a in track if _tag(a) == "A")
    return sorted(counts.items(), key=lambda kv: -kv[1])


def parse_csv(path: Path, unit: str = "s") -> list[SourceFile]:
    """Parse ``gloss,start,end`` with an optional ``file`` column."""
    scale = 0.001 if unit == "ms" else 1.0
    grouped: dict[str, SourceFile] = {}

    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv_module.DictReader(handle)
        required = {"gloss", "start", "end"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{path}: missing column(s) {sorted(missing)}; found {reader.fieldnames}"
            )
        for row_number, row in enumerate(reader, 2):
            name = row.get("file") or path.stem
            try:
                start = float(row["start"]) * scale
                end = float(row["end"]) * scale
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{row_number}: bad time value: {exc}") from exc
            value = (row["gloss"] or "").strip()
            if not value or end <= start:
                continue
            grouped.setdefault(name, SourceFile(name=name)).signs.append(
                Annotation(value, start, end)
            )

    for source in grouped.values():
        source.signs.sort(key=lambda a: a.start)
    return list(grouped.values())


def group_signs(
    signs: list[Annotation],
    speech: list[Annotation],
    gap_threshold: float,
    max_length: int,
    min_length: int,
) -> list[list[Annotation]]:
    """Split a sign stream into sequences.

    When a speech tier exists its annotation spans define the grouping, since
    that is the real unit of translation. Otherwise a pause heuristic applies.
    """
    if speech:
        groups: list[list[Annotation]] = []
        for utterance in speech:
            inside = [
                s for s in signs if s.start >= utterance.start - 0.05 and s.start < utterance.end
            ]
            for i in range(0, len(inside), max_length):
                chunk = inside[i : i + max_length]
                if len(chunk) >= min_length:
                    groups.append(chunk)
        return groups

    groups = []
    current: list[Annotation] = []
    previous_end: float | None = None
    for sign in signs:
        gap = 0.0 if previous_end is None else sign.start - previous_end
        if current and (gap >= gap_threshold or len(current) >= max_length):
            if len(current) >= min_length:
                groups.append(current)
            current = []
        current.append(sign)
        previous_end = sign.end
    if len(current) >= min_length:
        groups.append(current)
    return groups


def availability_for(
    group: list[Annotation],
    speech: list[Annotation],
    speech_rate: float,
) -> tuple[list[float], str]:
    """Compute ``available_at`` for a group. Returns ``(values, provenance)``."""
    if speech:
        # The content is fully known once the covering utterance finishes.
        start = group[0].start
        covering = [u for u in speech if u.start <= start < u.end]
        if covering:
            end = round(covering[0].end, 4)
            return [end] * len(group), "speech-tier segment end"

    # No speech track: synthesise a source timeline from an assumed speaking
    # rate, anchored at the first sign. The assumption propagates into every lag
    # number computed from this data.
    first = group[0].start
    return [round(first + i / speech_rate, 4) for i in range(len(group))], (
        f"synthesised at {speech_rate} words/s (NO SPEECH TIER)"
    )


def build_examples(sources: list[SourceFile], args: argparse.Namespace) -> tuple[list[dict], dict]:
    examples: list[dict] = []
    provenances: dict[str, int] = {}
    skipped = {"too_short": 0, "bad_duration": 0}

    for source in sources:
        groups = group_signs(
            source.signs,
            source.speech,
            gap_threshold=args.gap_threshold,
            max_length=args.max_length,
            min_length=args.min_length,
        )
        for group in groups:
            durations = [round(a.duration, 4) for a in group]
            if any(d < args.min_duration or d > args.max_duration for d in durations):
                skipped["bad_duration"] += 1
                continue
            available, provenance = availability_for(group, source.speech, args.speech_rate)
            provenances[provenance] = provenances.get(provenance, 0) + 1
            examples.append(
                {
                    "glosses": [a.value for a in group],
                    "durations": durations,
                    "available_at": available,
                    "source": source.name,
                }
            )

    meta = {
        "examples": len(examples),
        "sources": len(sources),
        "provenance": provenances,
        "skipped": skipped,
    }
    return examples, meta


def write_split(examples: list[dict], out: Path, val_fraction: float, seed: int) -> dict:
    rng = random.Random(seed)
    shuffled = examples[:]
    rng.shuffle(shuffled)

    cut = max(1, int(len(shuffled) * val_fraction)) if len(shuffled) > 1 else 0
    val, train = shuffled[:cut], shuffled[cut:]

    out.parent.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        path = out.with_suffix(f".{name}.jsonl")
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {path}  ({len(rows)} examples)")

    return {"train": len(train), "val": len(val)}


def summarise(examples: list[dict]) -> dict:
    durations = [d for ex in examples for d in ex["durations"]]
    lengths = [len(ex["glosses"]) for ex in examples]
    vocab = {g for ex in examples for g in ex["glosses"]}
    if not durations:
        return {}
    return {
        "vocab_size": len(vocab),
        "total_signs": len(durations),
        "duration_mean": round(statistics.fmean(durations), 4),
        "duration_median": round(statistics.median(durations), 4),
        "duration_min": round(min(durations), 4),
        "duration_max": round(max(durations), 4),
        "sequence_length_mean": round(statistics.fmean(lengths), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="format", required=True)

    elan = sub.add_parser("elan", help="ELAN .eaf annotation files")
    elan.add_argument("inputs", nargs="+", help=".eaf files or globs")
    elan.add_argument("--gloss-tier", required=True, help="tier holding sign glosses")
    elan.add_argument("--speech-tier", help="tier holding speech or translation")

    asllrp = sub.add_parser("asllrp", help="ASLLRP / NCSLGR SignStream XML export")
    asllrp.add_argument("inputs", nargs="+", help=".xml files or globs")
    asllrp.add_argument(
        "--gloss-field",
        default="main gloss",
        help="coding-scheme field holding sign glosses (substring match)",
    )
    asllrp.add_argument(
        "--translation-field",
        default="translation",
        help="field holding the English translation; '' to disable",
    )
    asllrp.add_argument("--unit", choices=["s", "ms", "frames"], default="ms")
    asllrp.add_argument("--fps", type=float, default=30.0, help="only used with --unit frames")
    asllrp.add_argument("--start-attr", help="override the start-time attribute name")
    asllrp.add_argument("--end-attr", help="override the end-time attribute name")

    csv_parser = sub.add_parser("csv", help="generic gloss,start,end CSV")
    csv_parser.add_argument("inputs", nargs="+")
    csv_parser.add_argument("--unit", choices=["s", "ms"], default="s")

    tiers = sub.add_parser("tiers", help="list tiers in .eaf files, then exit")
    tiers.add_argument("inputs", nargs="+")

    fields = sub.add_parser("fields", help="list fields in ASLLRP XML files, then exit")
    fields.add_argument("inputs", nargs="+")

    for p in (elan, asllrp, csv_parser):
        p.add_argument("--out", required=True, help="output prefix")
        p.add_argument("--gap-threshold", type=float, default=0.4)
        p.add_argument("--max-length", type=int, default=16)
        p.add_argument("--min-length", type=int, default=3)
        p.add_argument("--min-duration", type=float, default=0.08)
        p.add_argument("--max-duration", type=float, default=4.0)
        p.add_argument(
            "--speech-rate",
            type=float,
            default=3.0,
            help="assumed words/second when no speech tier exists",
        )
        p.add_argument("--val-fraction", type=float, default=0.15)
        p.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)

    paths: list[Path] = []
    for pattern in args.inputs:
        globbed = any(c in pattern for c in "*?[")
        matches = sorted(Path().glob(pattern)) if globbed else [Path(pattern)]
        paths.extend(matches)
    paths = [p for p in paths if p.exists()]
    if not paths:
        print(f"no input files matched {args.inputs}", file=sys.stderr)
        return 2

    if args.format in {"tiers", "fields"}:
        lister = list_tiers if args.format == "tiers" else list_asllrp_fields
        for path in paths:
            print(f"\n{path}")
            for name, count in lister(path):
                print(f"  {count:6d}  {name}")
        return 0

    print(f"reading {len(paths)} file(s)...")
    sources: list[SourceFile] = []
    if args.format == "elan":
        for path in paths:
            try:
                sources.append(parse_eaf(path, args.gloss_tier, args.speech_tier))
            except KeyError as exc:
                print(f"  skipped {exc}", file=sys.stderr)
    elif args.format == "asllrp":
        for path in paths:
            try:
                sources.append(
                    parse_asllrp(
                        path,
                        gloss_field=args.gloss_field,
                        translation_field=args.translation_field or None,
                        unit=args.unit,
                        fps=args.fps,
                        start_attr=args.start_attr,
                        end_attr=args.end_attr,
                    )
                )
            except KeyError as exc:
                print(f"  skipped {exc}", file=sys.stderr)
        if not sources:
            print(
                "\nNo gloss track matched. Run the 'fields' subcommand to see the\n"
                "field names in your files, then pass --gloss-field.",
                file=sys.stderr,
            )
    else:
        for path in paths:
            sources.extend(parse_csv(path, args.unit))

    if not sources:
        inspector = "fields" if args.format == "asllrp" else "tiers"
        print(
            f"no usable sources; run the '{inspector}' subcommand to inspect them",
            file=sys.stderr,
        )
        return 1

    examples, meta = build_examples(sources, args)
    if not examples:
        print("no examples survived filtering; loosen --min-length or the duration bounds")
        return 1

    print(f"\nbuilt {len(examples)} examples")
    counts = write_split(examples, Path(args.out), args.val_fraction, args.seed)

    stats = summarise(examples)
    meta.update({"splits": counts, "stats": stats, "args": vars(args)})
    meta_path = Path(args.out).with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    print(f"\nvocab {stats['vocab_size']}   signs {stats['total_signs']}")
    print(
        f"duration  mean {stats['duration_mean']}s  median {stats['duration_median']}s  "
        f"range {stats['duration_min']}-{stats['duration_max']}s"
    )
    print("\nprovenance of available_at:")
    for provenance, count in meta["provenance"].items():
        print(f"  {count:6d}  {provenance}")
        if "NO SPEECH TIER" in provenance:
            print(
                "          synthesised, not measured. Every lag number computed\n"
                "          from this data inherits the assumed speaking rate."
            )
    print(f"\nmetadata: {meta_path}")
    print(f"\nNext: python scripts/validate_dataset.py {args.out}.train.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
