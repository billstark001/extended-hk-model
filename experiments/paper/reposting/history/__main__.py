"""One entry point for the history-by-reposting experiment and its saved records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.experiments.lifecycle import Workflow
from common.runtime.concurrency import parse_concurrency


def main(argv=None):
    from .design import POLICIES, PROFILES

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare", help="Freeze a formal or bounded smoke design; no simulation")
    prepare.add_argument("--study", type=Path, required=True)
    prepare.add_argument("--profile", choices=PROFILES.names, default="formal")
    prepare.add_argument("--policy", choices=POLICIES, action="append")
    importer = commands.add_parser(
        "import-legacy", help="Authenticate and adopt existing pilot observations into SQLite"
    )
    importer.add_argument("--study", type=Path, required=True)
    importer.add_argument("--source", type=Path, required=True)
    importer.add_argument("--concurrency", type=parse_concurrency, default=4)
    importer.add_argument(
        "--verify-raw",
        action="store_true",
        help="Also rehash every raw gzip; default verifies producer identities and presence",
    )
    importer.add_argument("--limit", type=int, help="Import at most N missing observations")
    runner = commands.add_parser(
        "run", help="Execute only missing tasks through the common resumable lifecycle and ETA"
    )
    runner.add_argument("--study", type=Path, required=True)
    runner.add_argument("--micro-root", type=Path, default=Path(__file__).resolve().parents[5] / "social-media-models")
    runner.add_argument("--policy", choices=POLICIES, action="append")
    runner.add_argument("--concurrency", type=parse_concurrency, default=4)
    runner.add_argument("--limit", type=int, help="Run at most N missing tasks, after cache selection")
    state = commands.add_parser(
        "status", help="Authenticate the SQLite completion index without raw/runtime dependencies"
    )
    state.add_argument("--study", type=Path, required=True)
    analysis = commands.add_parser("analyze", help="Estimate six-block comparisons from SQLite; never simulate")
    analysis.add_argument("--study", type=Path, required=True)
    analysis.add_argument("--output", type=Path, required=True)
    plotter = commands.add_parser("plot", help="Render authenticated portable tables; no raw or estimator access")
    plotter.add_argument("--analysis", type=Path, required=True)
    plotter.add_argument("--output", type=Path, required=True)
    plotter.add_argument("--layout", choices=("pairedheatmap", "rawline", "groupedbar"), default="pairedheatmap")
    plotter.add_argument("--no-candidates", action="store_true", help="Render only the selected publication layout")
    args = parser.parse_args(argv)

    def action():
        if args.action == "plot":
            from .figure import plot

            receipt = plot(args.analysis, args.output, layout=args.layout, candidates=not args.no_candidates)
            return dict(
                output=str(args.output.resolve()), selected=receipt["selected"], files=receipt["selected_files"]
            )
        if args.action == "analyze":
            from .analysis import analyze

            return analyze(args.study, args.output)
        from . import study

        if args.action == "prepare":
            return dict(planned=len(study.prepare(args.study, profile=args.profile, policies=args.policy)["tasks"]))
        if args.action == "import-legacy":
            return study.import_legacy(
                args.source, args.study, concurrency=args.concurrency, verify_raw=args.verify_raw, limit=args.limit
            )
        if args.action == "run":
            return study.run(
                args.study,
                micro_root=args.micro_root,
                concurrency=args.concurrency,
                policies=args.policy,
                limit=args.limit,
            )
        return study.status(args.study)

    status_path = None if args.action in ("status", "plot") else args.study / "workflow.json"
    workflow = Workflow(
        {args.action: action},
        status_path=status_path,
        concurrency=getattr(args, "concurrency", None),
        resume=True,
        result_state=lambda result: result.get("state", "complete"),
    )
    result = workflow.dispatch(args.action)
    print(json.dumps(result, ensure_ascii=True, default=str))
    return 0


if __name__ == "__main__":
    import os

    from common.runtime.environment import runtime_environment

    for key, value in runtime_environment().items():
        if os.environ.get(key) != value:
            os.environ[key] = value
    raise SystemExit(main())
