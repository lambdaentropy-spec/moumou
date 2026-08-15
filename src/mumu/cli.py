"""Command line entry points.

    mumu simulate examples/announcement.jsonl
    mumu compare  examples/announcement.jsonl
    mumu sweep    examples/announcement.jsonl --param tau_0 --values 0.5,1,2,3,4
    mumu lexicon  examples/announcement.jsonl

``compare`` and ``sweep`` answer the two questions that matter: does the
controller help, and what should a given constant actually be.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from .asr import ScriptedSource
from .config import Config
from .lexicon import Lexicon
from .pipeline import build_pipeline
from .render import ConsoleSink, JsonlSink, MultiSink


def _load_config(path: str | None, lexicon: str | None = None) -> Config:
    config = Config.from_json(path) if path else Config()
    if lexicon:
        config.lexicon = lexicon
    return config


def _source(script: str) -> ScriptedSource:
    return ScriptedSource.from_jsonl(script)


def cmd_simulate(args: argparse.Namespace) -> int:
    config = _load_config(args.config, args.lexicon)
    if args.tau_0 is not None:
        config.policy.tau_0 = args.tau_0
    if args.allow_content_drop:
        config.policy.allow_content_drop = True
    if args.passthrough:
        config.policy.passthrough = True

    sinks: list = []
    if not args.quiet:
        sinks.append(ConsoleSink())
    if args.out:
        sinks.append(JsonlSink(args.out))

    pipeline = build_pipeline(config, sinks=[MultiSink(*sinks)] if sinks else None)
    report = pipeline.run_offline(_source(args.script))

    print()
    print(report.summary())
    if args.out:
        print(f"\nemissions written to {args.out}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Baseline versus controller, same input, side by side."""
    rows = []
    for label, mutate in (
        ("passthrough", lambda c: setattr(c.policy, "passthrough", True)),
        ("controller", lambda c: None),
        (
            "controller+drop",
            lambda c: setattr(c.policy, "allow_content_drop", True),
        ),
    ):
        config = _load_config(args.config, args.lexicon)
        mutate(config)
        pipeline = build_pipeline(config)
        report = pipeline.run_offline(_source(args.script))
        m = report.metrics
        rows.append(
            (
                label,
                m.mean_lag,
                m.max_lag,
                m.final_lag,
                m.drift_per_minute,
                m.compression_ratio,
                m.content_signs_dropped,
            )
        )

    print(f"{'variant':<18}{'mean':>7}{'max':>7}{'final':>7}{'drift':>9}{'kept':>7}{'lost':>6}")
    for label, mean, mx, final, drift, kept, lost in rows:
        print(
            f"{label:<18}{mean:6.2f}s{mx:6.2f}s{final:6.2f}s"
            f"{drift:+8.2f}/m{kept * 100:6.0f}%{lost:6d}"
        )
    print(
        "\n'lost' counts propositional signs removed. Any non-zero value is a "
        "product decision, not a win."
    )
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    """Vary one policy parameter and tabulate the effect."""
    values = [float(v) for v in args.values.split(",")]
    field_names = {f.name for f in dataclasses.fields(Config().policy)}
    if args.param not in field_names:
        print(f"unknown policy parameter {args.param!r}; choose from {sorted(field_names)}")
        return 2

    print(f"{args.param:>10}{'mean':>8}{'max':>8}{'drift':>10}{'kept':>7}  modes")
    for value in values:
        config = _load_config(args.config, args.lexicon)
        setattr(config.policy, args.param, value)
        report = build_pipeline(config).run_offline(_source(args.script))
        m = report.metrics
        print(
            f"{value:10.2f}{m.mean_lag:7.2f}s{m.max_lag:7.2f}s"
            f"{m.drift_per_minute:+9.2f}/m{m.compression_ratio * 100:6.0f}%  {m.mode_counts}"
        )
    return 0


def cmd_lexicon(args: argparse.Namespace) -> int:
    """Coverage report: is the domain actually closed?"""
    config = _load_config(args.config, args.lexicon)
    lexicon = Lexicon.from_json(config.lexicon)
    source = _source(args.script)
    tokens = [w.text.strip(".,;:!?") for w in source.words()]

    coverage = lexicon.coverage(tokens)
    print(f"lexicon entries   {lexicon.size}")
    print(f"distinct glosses  {len(lexicon.glosses())}")
    print(f"tokens in script  {len(tokens)}")
    print(f"coverage          {coverage * 100:.1f}%")

    report = build_pipeline(config).run_offline(source)
    if report.unknown_tokens:
        print("\nunmatched tokens, commonest first:")
        for token, count in report.unknown_tokens:
            print(f"  {count:4d}  {token}")
        print(
            "\nEach of these is fingerspelled, which is slow and drives lag up. "
            "Adding them to the lexicon is usually the cheapest latency win "
            "available."
        )
    if coverage < 0.95:
        print(
            f"\nCoverage is {coverage * 100:.1f}%. Below ~95% the domain is not "
            "closed enough for a clip-library approach. Narrow the domain or "
            "grow the lexicon before building further."
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    # Shared options accepted either before or after the subcommand. SUPPRESS
    # stops the subparser copy from overwriting a value given globally.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config", default=argparse.SUPPRESS, help="path to a JSON config file"
    )
    common.add_argument(
        "--lexicon",
        default=argparse.SUPPRESS,
        help="override the lexicon path, e.g. data/lexicon.fr-lsf.json",
    )

    parser = argparse.ArgumentParser(
        prog="mumu", description=__doc__.split("\n")[0], parents=[common]
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "simulate",
        parents=[common],
        help="run one configuration and print the timeline",
    )
    p.add_argument("script", help="timed transcript (.jsonl)")
    p.add_argument("--out", help="write emission records to this .jsonl")
    p.add_argument("--tau-0", dest="tau_0", type=float, help="override baseline tolerance")
    p.add_argument("--allow-content-drop", action="store_true")
    p.add_argument("--passthrough", action="store_true", help="disable the controller")
    p.add_argument("--quiet", action="store_true", help="metrics only")
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser(
        "compare", parents=[common], help="baseline vs controller on the same input"
    )
    p.add_argument("script")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("sweep", parents=[common], help="vary one policy parameter")
    p.add_argument("script")
    p.add_argument("--param", default="tau_0")
    p.add_argument("--values", default="0.5,1.0,2.0,3.0,4.0")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser(
        "lexicon", parents=[common], help="lexicon coverage against a script"
    )
    p.add_argument("script")
    p.set_defaults(func=cmd_lexicon)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for name in ("config", "lexicon"):
        if not hasattr(args, name):
            setattr(args, name, None)
    if not Path(args.script).exists():
        print(f"no such script: {args.script}", file=sys.stderr)
        return 2
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
