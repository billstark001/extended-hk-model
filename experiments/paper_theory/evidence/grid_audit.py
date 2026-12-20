"""Conditional grid audit. Run all stages or replay an authenticated study offline."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sqlite3
from contextlib import closing
from pathlib import Path

from common.experiments.lifecycle import session_lock
from common.io.json import atomic_json, read_json, sha
from common.io.paths import reject_output_overlap
from common.io.references import source_hashes
from common.io.tables import write_csv
from common.runtime.concurrency import parse_concurrency
from common.runtime.failures import ProtocolError
from common.storage.tables import write_tables

from .grid_audit_analysis import analysis_rows
from .grid_audit_run import design, execute, freeze, load_records, read_plan, verify_receipt
from .storage import DATABASE

ANALYSIS = "analysis.sqlite"
TABLE = "conditional_ensemble_grid"


def _summary(rows, plan):
    w1 = {(r["epsilon"], r["initial"], r["bins"]): r["w1"] for r in rows}
    return [
        {"epsilon": e, "initial": i, **{f"w1_B{b}": w1[e, i, b] for b in plan["bins"]}}
        for e in plan["epsilons"]
        for i in range(plan["initials"])
    ]


def _sources():
    root = Path(__file__).resolve().parents[3]
    here = Path(__file__).parent
    return source_hashes(
        [
            Path(__file__),
            here / "grid_audit_analysis.py",
            here / "protocol.py",
            root / "src/common/statistics.py",
            root / "src/theory/scaling.py",
            root / "src/common/numerics/distributions.py",
            root / "src/theory/grid_statistics.py",
            root / "src/theory/energy_statistics.py",
            root / "src/theory/release/ensemble.py",
            root / "src/theory/release/means.py",
        ],
        root=root,
    )


def _check_database(path):
    for suffix in ("-wal", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ProtocolError(f"analysis database has an outstanding journal: {sidecar}")


def analyze(directory, plan):
    """Recompute all tabular products using the frozen plan and complete raw data."""
    root = directory / "analysis"
    reject_output_overlap(root, [directory / DATABASE, directory / "plan.json", directory / "build"])
    records = load_records(directory, plan)
    fields: list[dict] = []
    rows = analysis_rows(plan, records, fields=fields)
    tables = {TABLE: rows, "comparison_fields": fields, "grid_summary": _summary(rows, plan)}
    _check_database(root / ANALYSIS)
    write_tables(root / ANALYSIS, tables)
    for name, values in tables.items():
        write_csv(root / f"{name}.csv", values)
    files = [ANALYSIS, *(f"{name}.csv" for name in tables)]
    atomic_json(
        root / "manifest.json",
        {
            "schema": 2,
            "plan_fingerprint": plan["plan_fingerprint"],
            "coordinates": {key: plan[key] for key in ("epsilons", "initials", "bins", "reference_bins")},
            "execution_sha256": sha(directory / "execution.json"),
            "raw_sha256": read_json(directory / "execution.json")["database_sha256"],
            "analysis_sources": _sources(),
            "analysis_protocol": plan["analysis_protocol"],
            "window_policy": "common_observed",
            "horizon_tau": plan["horizon_tau"],
            "tasks": len(records),
            "micro_trajectories": sum(r["task"]["kind"] == "micro_only" for r in records),
            "map_trajectories": len(rows),
            "rows": {name: len(values) for name, values in tables.items()},
            "files": {name: sha(root / name) for name in files},
        },
    )
    return root


def plot(directory, output=None, *, tables_only=False):
    """Render verified SQLite rows directly. CSV exports are never inputs."""
    from .grid_audit_figures import render

    root = directory if tables_only else directory / "analysis"
    manifest = read_json(root / "manifest.json")
    db = root / ANALYSIS
    _check_database(db)
    if manifest["schema"] != 2 or manifest["files"][ANALYSIS] != sha(db):
        raise ProtocolError("grid analysis differs from the sealed run or database")
    if not tables_only:
        plan = read_plan(directory)
        receipt = verify_receipt(directory, plan)
        if (
            manifest["plan_fingerprint"] != plan["plan_fingerprint"]
            or manifest["execution_sha256"] != sha(directory / "execution.json")
            or manifest["raw_sha256"] != receipt["database_sha256"]
            or any(plan[k] != v for k, v in manifest["coordinates"].items())
        ):
            raise ProtocolError("grid analysis differs from the sealed run")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        rows = [
            dict(row) for row in conn.execute("SELECT * FROM conditional_ensemble_grid ORDER BY epsilon,initial,bins")
        ]
    coords = manifest["coordinates"]
    if (
        len(rows) != manifest["rows"][TABLE]
        or {r["epsilon"] for r in rows} != set(coords["epsilons"])
        or {r["initial"] for r in rows} != set(range(coords["initials"]))
        or {r["bins"] for r in rows} != set(coords["bins"])
        or {r["reference_bins"] for r in rows} != {coords["reference_bins"]}
    ):
        raise ProtocolError("incomplete grid analysis")
    target = directory / "figures" if output is None else output
    reject_output_overlap(target, [root, directory / DATABASE, directory / "plan.json", directory / "build"])
    products = render(rows, target)
    atomic_json(
        target / "manifest.json",
        {
            "schema": 2,
            "plan_fingerprint": manifest["plan_fingerprint"],
            "verified_raw": not tables_only,
            "analysis_manifest_sha256": sha(root / "manifest.json"),
            "analysis_database_sha256": sha(db),
            **products,
        },
    )
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "analyze", "plot"))
    parser.add_argument("--directory", "--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Optional external figure directory for plot")
    parser.add_argument(
        "--tables-only", action="store_true", help="Plot a portable analysis directory without raw data"
    )
    parser.add_argument("--concurrency", type=parse_concurrency, default=2)
    parser.add_argument(
        "--backend",
        choices=("purego", "accelerate", "openblas"),
        default="accelerate" if platform.system() == "Darwin" else "purego",
    )
    parser.add_argument("--meso-root", type=Path)
    parser.add_argument("--micro-root", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Short six-task software check for plan/run")
    args = parser.parse_args(argv)
    if args.smoke and args.action not in ("run", "plan"):
        parser.error("offline analysis and plotting always use the saved plan")
    if args.output_dir and args.action != "plot":
        parser.error("only plot accepts --output-dir")
    if args.tables_only and (args.action != "plot" or not args.output_dir):
        parser.error("--tables-only requires plot and a separate --output-dir")
    for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    directory = args.directory.resolve()
    if args.action in ("plan", "run"):
        plan = design((0.4,), initials=1, processes=2, horizon=0.2) if args.smoke else design()
        if args.action == "plan":
            with session_lock(directory):
                frozen = freeze(directory, plan)
            print(json.dumps({"tasks": len(plan["tasks"]), "plan_fingerprint": frozen["plan_fingerprint"]}))
            return frozen
        execute(directory, plan, args.concurrency, args.backend, meso_root=args.meso_root, micro_root=args.micro_root)
    if args.action == "plot":
        return plot(directory, args.output_dir, tables_only=args.tables_only)
    frozen = read_plan(directory)
    with session_lock(directory / "analysis"):
        result = analyze(directory, frozen)
        if args.action == "run":
            plot(directory)
    return result


if __name__ == "__main__":
    main()
