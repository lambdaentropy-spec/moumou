#!/usr/bin/env python3
"""Preflight a training file before it costs GPU quota.

Checks schema conformance, then looks for the pathologies that make
sign-duration data quietly worthless. Stdlib only.

    python scripts/validate_dataset.py data/processed/asl.train.jsonl
    python scripts/validate_dataset.py data/processed/asl.{train,val}.jsonl --strict

Exit code 0 means safe to train, 1 means errors, 2 means warnings only.
``--strict`` turns warnings into errors.

The heuristic checks exist because the most likely way this project acquires
bad data is motion-energy segmentation: thresholding frame-to-frame movement
and calling each movement episode a sign. Under coarticulation adjacent signs
run together with no measurable pause, so those episodes span several signs,
and the resulting durations are systematically too long and too uniform.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

MIN_PLAUSIBLE = 0.10
MAX_PLAUSIBLE = 3.0
"""Signs longer than this are usually merged segments, not single signs."""


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.notes: list[str] = []

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def note(self, message: str) -> None:
        self.notes.append(message)

    def exit_code(self, strict: bool) -> int:
        if self.errors:
            return 1
        if self.warnings and strict:
            return 1
        return 2 if self.warnings else 0


def load(path: Path, report: Report) -> list[dict]:
    rows: list[dict] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            report.error(f"{path.name}:{lineno}: invalid JSON: {exc}")
    return rows


def check_schema(rows: list[dict], path: Path, report: Report) -> list[dict]:
    """Structural conformance. Anything failing here cannot be trained on."""
    required = ("glosses", "durations", "available_at")
    valid: list[dict] = []

    for index, row in enumerate(rows):
        prefix = f"{path.name}[{index}]"
        missing = [key for key in required if key not in row]
        if missing:
            report.error(f"{prefix}: missing field(s) {missing}")
            continue

        n = len(row["glosses"])
        if not (len(row["durations"]) == len(row["available_at"]) == n):
            report.error(
                f"{prefix}: ragged: {n} glosses, {len(row['durations'])} durations, "
                f"{len(row['available_at'])} availability stamps"
            )
            continue
        if n == 0:
            report.error(f"{prefix}: empty example")
            continue
        if any(not isinstance(g, str) or not g for g in row["glosses"]):
            report.error(f"{prefix}: empty or non-string gloss")
            continue
        try:
            durations = [float(d) for d in row["durations"]]
            available = [float(a) for a in row["available_at"]]
        except (TypeError, ValueError):
            report.error(f"{prefix}: non-numeric duration or availability")
            continue
        if any(d <= 0 for d in durations):
            report.error(f"{prefix}: non-positive duration")
            continue
        if any(b < a for a, b in zip(available, available[1:])):
            report.error(f"{prefix}: available_at is not non-decreasing")
            continue

        valid.append(row)

    return valid


def check_distribution(rows: list[dict], report: Report) -> dict:
    durations = [float(d) for row in rows for d in row["durations"]]
    if not durations:
        report.error("no durations to analyse")
        return {}

    mean = statistics.fmean(durations)
    median = statistics.median(durations)
    stdev = statistics.pstdev(durations)
    stats = {
        "signs": len(durations),
        "mean": mean,
        "median": median,
        "stdev": stdev,
        "min": min(durations),
        "max": max(durations),
    }

    if stdev < 0.02:
        report.error(
            f"duration standard deviation is {stdev:.4f}s; the targets are "
            "effectively constant. A model cannot learn anything here, and a "
            "flat loss curve will look like convergence."
        )
    elif stdev / mean < 0.15:
        report.warn(
            f"durations are unusually uniform (cv={stdev / mean:.2f}). Real sign "
            "durations vary considerably; check the segmentation."
        )

    too_long = sum(1 for d in durations if d > MAX_PLAUSIBLE)
    if too_long:
        share = too_long / len(durations)
        message = (
            f"{too_long} sign(s) ({share:.1%}) exceed {MAX_PLAUSIBLE}s. Single signs "
            "are rarely this long; these are typically merged segments from "
            "motion-energy segmentation spanning several signs."
        )
        (report.error if share > 0.05 else report.warn)(message)

    too_short = sum(1 for d in durations if d < MIN_PLAUSIBLE)
    if too_short:
        report.warn(f"{too_short} sign(s) below {MIN_PLAUSIBLE}s, likely detection noise")

    if mean > 1.2:
        report.warn(
            f"mean duration {mean:.2f}s is high. Running signing is roughly two "
            "signs per second; a mean this large suggests boundaries are being "
            "missed and signs merged."
        )

    return stats


def check_vocabulary(rows: list[dict], report: Report) -> dict:
    glosses = [g for row in rows for g in row["glosses"]]
    counts = Counter(glosses)
    singletons = sum(1 for c in counts.values() if c == 1)

    if counts:
        share = singletons / len(counts)
        if share > 0.5:
            report.warn(
                f"{share:.0%} of glosses appear exactly once. The embedding table "
                "will mostly memorise; consider a minimum count threshold."
            )
        most_common, top_count = counts.most_common(1)[0]
        if top_count / len(glosses) > 0.2:
            report.warn(
                f"gloss {most_common!r} is {top_count / len(glosses):.0%} of all "
                "tokens; check for an annotation artefact or a placeholder value"
            )

    return {"vocab": len(counts), "tokens": len(glosses), "singletons": singletons}


def check_availability(rows: list[dict], report: Report) -> None:
    """Detect the segment-level-repeat case, and pure synthesis."""
    repeated = 0
    for row in rows:
        available = row["available_at"]
        if len(set(available)) == 1 and len(available) > 1:
            repeated += 1

    if repeated:
        share = repeated / len(rows)
        report.note(
            f"{share:.0%} of examples repeat one availability stamp across all "
            "signs, meaning segment-level alignment. Workable, but per-sign "
            "lag within a segment is not being modelled."
        )

    # Perfectly regular spacing means synthesis, not measurement.
    synthetic = 0
    for row in rows:
        available = row["available_at"]
        if len(available) < 3:
            continue
        gaps = [round(b - a, 6) for a, b in zip(available, available[1:])]
        if len(set(gaps)) == 1 and gaps[0] > 0:
            synthetic += 1
    if synthetic and synthetic / len(rows) > 0.5:
        report.warn(
            f"{synthetic / len(rows):.0%} of examples have perfectly uniform "
            "availability spacing. This is synthesised from an assumed speaking "
            "rate, not measured. Lag results will reflect that assumption."
        )


def check_split_overlap(train: list[dict], val: list[dict], report: Report) -> None:
    if not train or not val:
        return
    train_vocab = {g for row in train for g in row["glosses"]}
    val_vocab = {g for row in val for g in row["glosses"]}
    if not val_vocab:
        return
    oov = val_vocab - train_vocab
    share = len(oov) / len(val_vocab)
    if share > 0.3:
        report.warn(
            f"{share:.0%} of validation glosses are unseen in training. "
            "Validation loss will mostly measure the unknown-token path."
        )
    else:
        report.note(f"validation OOV rate {share:.1%}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="+", help="JSONL files; train first if giving two")
    parser.add_argument("--strict", action="store_true", help="treat warnings as errors")
    args = parser.parse_args(argv)

    report = Report()
    loaded: list[tuple[Path, list[dict]]] = []

    for name in args.files:
        path = Path(name)
        if not path.exists():
            print(f"no such file: {path}", file=sys.stderr)
            return 1
        rows = load(path, report)
        valid = check_schema(rows, path, report)
        loaded.append((path, valid))
        print(f"{path.name}: {len(rows)} rows, {len(valid)} schema-valid")

    combined = [row for _, rows in loaded for row in rows]
    if not combined:
        print("\nno valid examples", file=sys.stderr)
        return 1

    stats = check_distribution(combined, report)
    vocab = check_vocabulary(combined, report)
    check_availability(combined, report)
    if len(loaded) >= 2:
        check_split_overlap(loaded[0][1], loaded[1][1], report)

    print("\nstatistics")
    if stats:
        print(f"signs            {stats['signs']}")
        print(f"duration mean    {stats['mean']:.3f}s   median {stats['median']:.3f}s")
        print(f"duration stdev   {stats['stdev']:.3f}s")
        print(f"duration range   {stats['min']:.3f}s - {stats['max']:.3f}s")
    print(f"vocabulary       {vocab['vocab']} glosses over {vocab['tokens']} tokens")
    print(f"singletons       {vocab['singletons']}")

    grouped = (("NOTE", report.notes), ("WARN", report.warnings), ("ERROR", report.errors))
    for label, items in grouped:
        for item in items:
            print(f"\n[{label}] {item}")

    code = report.exit_code(args.strict)
    print()
    if code == 0:
        print("PASS: safe to train.")
        print(f"  python -m mumu.learn.train --data {args.files[0]} --beta 0.0   # control")
        print(f"  python -m mumu.learn.train --data {args.files[0]} --beta 0.5")
    elif code == 2:
        print("PASS WITH WARNINGS: read them before spending GPU time.")
    else:
        print("FAIL: fix the errors above before training.")

    # 0 clean, 2 warnings, 1 errors. Warnings are non-zero but distinct from
    # failure so CI can choose which to gate on; --strict promotes them to 1.
    return code


if __name__ == "__main__":
    raise SystemExit(main())
