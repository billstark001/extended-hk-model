import argparse
import json
import sys
from pathlib import Path
from common.io.json import json_default

from experiments.paper.analysis_designs import get_mode_names, run_mode
from experiments.paper.protocols import TASKS

DEFAULT_STAT_CONCURRENCY = 6


def _positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("concurrency must be positive")
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper.analyze",
        description="Generate scenario statistics and upsert them into stats DB.",
    )
    parser.add_argument("mode", choices=get_mode_names(), help="Statistic mode to run.")
    parser.add_argument("instance_name", nargs="?", help="Simulation workspace instance name defined in sim_ws.json.")
    parser.add_argument(
        "-c",
        "--concurrency",
        type=_positive_int,
        default=DEFAULT_STAT_CONCURRENCY,
        help=f"Worker process count (default {DEFAULT_STAT_CONCURRENCY}).",
    )
    parser.add_argument("--design", choices=TASKS.names,
                        help="Canonical study design, required explicitly for a kh=0 local check.")
    parser.add_argument("--opinion-peak-distance", type=int, choices=(20, 50), default=50,
                        help="Peak separation in the 1001-point grid; 50 is primary, 20 is explicit sensitivity.")
    parser.add_argument("--leiden-seed", type=int, default=20261130,
                        help="Frozen directed-modularity Leiden analysis seed.")
    parser.add_argument("--database", type=Path, help="Independent document statistics database.")
    parser.add_argument("--raw-root", type=Path, help="Direct directory containing the raw scenario subdirectories.")
    parser.add_argument(
        "--origin", help="Explicit source dataset label; direct raw-root paths default to their absolute path."
    )
    parser.add_argument("--limit", type=int, help="Analyze only the first N planned tasks, for a bounded smoke run.")
    parser.add_argument("--tasks", nargs="+", help="Explicit task names from the selected design; omission selects all tasks.")
    parser.add_argument(
        "--metadata-source", choices=("record", "original-design"), default="record",
        help="Read recorded metadata, or explicitly declare the original design for historical records lacking metadata.json.",
    )
    parser.add_argument(
        "--endpoint-complement", action=argparse.BooleanOptionalAction, default=True,
        help="Include (1-I_p(T))*I_h(T) in I_w (default); --no-endpoint-complement keeps only the observed integral.",
    )
    parser.add_argument(
        "--force", action="store_true", help="Recompute rather than reuse matching completed documents."
    )
    parser.add_argument(
        "--include-pathway-probe",
        action="store_true",
        help="Also collect independent P/E first passage using the native probe.",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Print the analysis plan without reading raw data or writing statistics.",
    )
    return parser


def main(argv: list[str] | None = None):
    if argv is None:
        argv = sys.argv[1:]
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.instance_name is None and args.raw_root is None:
        parser.error("provide an instance_name or --raw-root")

    result = run_mode(
        args.mode,
        args.instance_name,
        args.concurrency,
        database=args.database,
        limit=args.limit,
        force=args.force,
        include_pathway_probe=args.include_pathway_probe,
        plan_only=args.plan_only,
        raw_root=args.raw_root,
        origin=args.origin,
        endpoint_complement=args.endpoint_complement,
        task_names=args.tasks,
        metadata_source=args.metadata_source,
        design=args.design,
        opinion_peak_distance=args.opinion_peak_distance,
        leiden_seed=args.leiden_seed,
    )
    print(json.dumps(result, indent=2, default=json_default))
    return result


if __name__ == "__main__":
    result = main()
    if result.state in ("partial", "failed", "interrupted"):
        raise SystemExit(1)
