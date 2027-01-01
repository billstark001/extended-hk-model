"""Collect bounded R/V observations from explicit fresh or historical raw runs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common.io.json import atomic_json, fingerprint, read_json, sha
from common.io.paths import reject_output_overlap
from common.io.references import portable_path, source_hashes
from common.io.tables import write_csv
from common.runtime.concurrency import parse_concurrency, validate_concurrency
from common.settings import REPOSITORY_ROOT
from ehk.analysis.activity import COLLECTION_SCHEMA, IDENTITY, censor_run, load_run, measure_run, write_run

from .design import historical_selection, observation_horizon, selection_csv, validate_selection


def collect(rows, output, *, unavailable=(), concurrency=1, source_receipts=(), censors=()):
    """Publish resumable per-run caches and a completion marker after all succeed.

    Existing run caches are reused only after their selected raw prefix is read
    again and its content identity agrees. This also detects same-size changes
    whose timestamps were preserved. Failed/incomplete collections have no
    completion marker and cannot be analyzed as a complete cohort.
    """
    output = Path(output).resolve()
    validate_concurrency(concurrency)
    records = validate_selection(rows).to_dict("records")
    cutoff_map = {(item["dataset"], item["name"]): item for item in censors}
    if len(cutoff_map) != len(censors) or set(cutoff_map) - {(r["dataset"], r["name"]) for r in records}:
        raise ValueError("duplicate cutoff or cutoff outside selected cohort")
    reject_output_overlap(output, [row["run_path"] for row in records])
    output.mkdir(parents=True, exist_ok=True)
    source = source_hashes(
        [__file__, Path(__file__).with_name("design.py"), REPOSITORY_ROOT / "src/ehk/analysis/activity.py"],
        root=REPOSITORY_ROOT,
    )
    producer_id = fingerprint(source)
    selection = []
    for row in records:
        row["horizon"] = int(row.get("horizon", observation_horizon(row["alpha"], row["q"])))
        row["epsilon"] = float(row.get("epsilon", 0.45))
        selection.append({**row, "run_path": portable_path(row["run_path"], base=output)})
    identity = fingerprint(
        {
            "selection": [{k: r[k] for k in (*IDENTITY, "history", "horizon", "epsilon")} for r in records],
            "producer": producer_id,
            "raw_sources": [{"role": item["role"], "sha256": item["sha256"]} for item in source_receipts],
            "quality_cutoffs": list(censors),
        }
    )
    plan = {
        "schema": "ehk-activity-plan/v1",
        "path_base": "manifest-directory",
        "collection_id": identity,
        "selected": len(records),
        "source_hashes": source,
        "producer_id": producer_id,
        "sources": list(source_receipts),
        "quality_cutoffs": list(censors),
    }
    plan_path = output / "collection_plan.json"
    if plan_path.exists():
        if read_json(plan_path) != plan:
            raise ValueError("output contains a different activity collection plan")
    else:
        if any(output.iterdir()):
            raise ValueError("new collection output must be empty")
        atomic_json(plan_path, plan)
    write_csv(output / "selection.csv", selection)
    write_csv(output / "unavailable_slots.csv", unavailable)
    (output / "collection_complete.json").unlink(missing_ok=True)

    def one(row):
        cache = output / "cache" / row["dataset"] / f"{row['name']}-h{row['horizon']}.npz"
        cache_identity = {key: row[key] for key in (*IDENTITY, "history")}
        if "replicate" in row:
            cache_identity["replicate"] = row["replicate"]
        counts, activity, meta = measure_run(
            row["run_path"], row["horizon"], identity=cache_identity, epsilon=float(row.get("epsilon", 0.45))
        )
        first_bad = meta["opinion_qa"]["first_bad_update"]
        cutoff = cutoff_map.get((row["dataset"], row["name"]))
        if first_bad is not None and (cutoff is None or cutoff["from_update_t"] > first_bad):
            raise ValueError(f"invalid HK opinion update at t={first_bad}; provide an evidenced cutoff before it")
        if cutoff is not None:
            counts, activity, meta = censor_run(counts, activity, meta, cutoff)
        meta.update(producer_id=producer_id, source_hashes=source)
        if cache.exists():
            prior_counts, prior_v, prior_meta = load_run(cache)

            # Filesystem timestamps are live read-stability checks, not observation identity.
            # Content prefix hashes, source metadata, producer, parameters, QA and arrays remain exact.
            def semantic(value):
                result = dict(value)
                for field in ("source_members", "parent_source_members"):
                    if field in result:
                        result[field] = {
                            name: {k: v for k, v in info.items() if k != "mtime_ns"}
                            for name, info in result[field].items()
                        }
                # A censored raw measurement's metadata hash includes its parent's live file stats.
                result.pop("parent_metadata_sha256", None)
                return result

            if (
                semantic(prior_meta) != semantic(meta)
                or not np.array_equal(prior_counts, counts)
                or not np.array_equal(prior_v, activity)
            ):
                raise ValueError(f"cached prefix or source changed: {row['dataset']}/{row['name']}")
        else:
            write_run(cache, counts, activity, meta)
        return {
            **cache_identity,
            "horizon": row["horizon"],
            "T": meta["T"],
            "observed_len": meta["observed_len"],
            "cache_path": portable_path(cache, base=output),
            "cache_sha256": sha(cache),
            "qc_censor_from": meta.get("qc_censor_from"),
            "qc_censor_reason": meta.get("qc_reason"),
        }

    completed = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for number, row in enumerate(pool.map(one, records), 1):
            completed.append(row)
            if number % 100 == 0 or number == len(records):
                print(f"Collected {number}/{len(records)} activity prefixes", flush=True)
    write_csv(output / "manifest.csv", completed)
    atomic_json(
        output / "collection_complete.json",
        {
            "schema": COLLECTION_SCHEMA,
            "path_base": "manifest-directory",
            "collection_id": identity,
            "selected": len(records),
            "successful": len(completed),
            "failures": [],
            "producer_id": producer_id,
            "manifest_sha256": sha(output / "manifest.csv"),
            "selection_sha256": sha(output / "selection.csv"),
            "unavailable_slots_sha256": sha(output / "unavailable_slots.csv"),
            "source_hashes": source,
            "quality_cutoffs": list(censors),
        },
    )
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path, help="CSV paths resolve against its containing directory")
    parser.add_argument("--database", type=Path, action="append")
    parser.add_argument("--origin", action="append")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument(
        "--concurrency", type=parse_concurrency, default=8, help="simultaneous run readers (default: 8)"
    )
    parser.add_argument("--horizon", type=int, help="override the nominal slow-clock horizon")
    parser.add_argument("--censors", type=Path, help="JSON list of evidenced dataset/name/from_update_t cutoffs")
    args = parser.parse_args(argv)
    sources, unavailable = [], []
    if args.selection:
        if args.database or args.raw_root or args.origin:
            parser.error("--selection is independent of database selection")
        rows = selection_csv(args.selection)
        sources.append(
            {
                "role": "selection",
                "path": portable_path(args.selection, base=args.output),
                "sha256": sha(args.selection),
            }
        )
    else:
        if not args.database or not args.raw_root or not args.origin:
            parser.error("supply --selection or --database, --origin and --raw-root")
        rows, unavailable = historical_selection(args.database, args.raw_root, origins=args.origin)
        sources = [
            {"role": "statistics", "path": portable_path(path, base=args.output), "sha256": sha(path)}
            for path in args.database
        ]
    if args.horizon is not None:
        if args.horizon < 1:
            parser.error("--horizon must be positive")
        rows["horizon"] = args.horizon
    collect(
        rows,
        args.output,
        unavailable=unavailable,
        concurrency=args.concurrency,
        source_receipts=sources,
        censors=read_json(args.censors) if args.censors else [],
    )


if __name__ == "__main__":
    main()
