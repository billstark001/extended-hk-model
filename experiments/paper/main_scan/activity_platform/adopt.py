"""Import saved activity prefixes without raw archives or changing frozen evidence."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from common.io.atomic import atomic_path
from common.io.json import atomic_json, fingerprint, read_json, sha
from common.io.paths import reject_output_overlap
from common.io.references import portable_path, source_hashes
from common.io.tables import write_csv
from common.settings import REPOSITORY_ROOT
from ehk.analysis.activity import (
    COLLECTION_SCHEMA,
    IDENTITY,
    aggregate_collection,
    censor_run,
    load_run,
    read_manifest,
    write_run,
)


def adopt(collection, output, *, censors=()):
    """Copy authenticated NPZ members and publish a portable independent collection.

    Unchanged NPZ bytes retain their original producer metadata. A declarative
    cutoff retains updates [0,from_update_t) of both arrays and records parent
    hashes, reason and evidence. It does not modify original T/horizon, repair
    opinions, or recertify full-run outcome statistics.
    """
    collection, output = Path(collection).resolve(), Path(output).resolve()
    reject_output_overlap(output, [collection])
    rows = read_manifest(collection)
    reject_output_overlap(output, rows.cache_path)
    parent_before = {name: sha(collection / name) for name in ("manifest.csv", "selection.csv", "collection_complete.json")}
    cutoffs = {}
    for censor in censors:
        identity = (censor["dataset"], censor["name"])
        if identity in cutoffs or type(censor["from_update_t"]) is not int or censor["from_update_t"] < 1:
            raise ValueError("duplicate or invalid activity cutoff")
        if not isinstance(censor.get("reason"), str) or not censor["reason"].strip():
            raise ValueError("activity cutoff requires a concrete reason")
        if not isinstance(censor.get("evidence_sha256"), str) or len(censor["evidence_sha256"]) != 64:
            raise ValueError("activity cutoff requires the SHA256 of its evidence")
        cutoffs[identity] = censor
    identities = set(rows[["dataset", "name"]].itertuples(index=False, name=None))
    if set(cutoffs) - identities:
        raise ValueError("cutoff refers to an unselected run")
    parent_receipt = read_json(collection / "collection_complete.json")
    source = source_hashes([__file__, REPOSITORY_ROOT / "src/ehk/analysis/activity.py"], root=REPOSITORY_ROOT)
    plan = {
        "schema": "ehk-activity-adoption-plan/v1",
        "path_base": "manifest-directory",
        "source_collection": portable_path(collection, base=output),
        "source_collection_receipt_sha256": sha(collection / "collection_complete.json"),
        "source_manifest_sha256": sha(collection / "manifest.csv"),
        "censors": list(censors),
        "source_hashes": source,
    }
    collection_id = fingerprint(
        {key: value for key, value in plan.items() if key not in ("path_base", "source_collection")}
    )
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "collection_plan.json"
    if plan_path.exists():
        if read_json(plan_path) != plan:
            raise ValueError("output contains a different activity import")
    else:
        if any(output.iterdir()):
            raise ValueError("new activity import output must be empty")
        atomic_json(plan_path, plan)
    (output / "collection_complete.json").unlink(missing_ok=True)
    members, selection = [], []
    for row in rows.to_dict("records"):
        counts, activity, meta = load_run(row["cache_path"])
        identity = (row["dataset"], row["name"])
        target = output / "cache" / row["dataset"] / (row["name"] + ".npz")
        if identity in cutoffs:
            censor = cutoffs[identity]
            retained_counts, retained_v, derived_meta = censor_run(counts, activity, meta, censor)
            derived_meta.update(
                parent_cache_sha256=row["cache_sha256"], producer_id=fingerprint(source), source_hashes=source
            )
            write_run(target, retained_counts, retained_v, derived_meta)
            meta = derived_meta
        else:
            if target.exists():
                if sha(target) != row["cache_sha256"]:
                    raise ValueError("previously copied activity cache differs")
            else:
                with atomic_path(target) as temporary:
                    shutil.copyfile(row["cache_path"], temporary)
            if sha(target) != row["cache_sha256"]:
                raise ValueError("activity copy changed observed bytes")
        head = {key: row[key] for key in (*IDENTITY, "history")}
        if "replicate" in row:
            head["replicate"] = row["replicate"]
        selection.append(head)
        members.append(
            {
                **head,
                "T": meta["T"],
                "horizon": meta["horizon"],
                "observed_len": meta["observed_len"],
                "cache_path": portable_path(target, base=output),
                "cache_sha256": sha(target),
                "qc_censor_from": meta.get("qc_censor_from"),
                "qc_censor_reason": meta.get("qc_reason"),
            }
        )
    write_csv(output / "manifest.csv", members)
    write_csv(output / "selection.csv", selection)
    unavailable_path = collection / "unavailable_slots.csv"
    unavailable = None
    if unavailable_path.exists():
        with atomic_path(output / "unavailable_slots.csv") as temporary:
            shutil.copyfile(unavailable_path, temporary)
        unavailable = sha(output / "unavailable_slots.csv")
    if any(sha(collection / name) != digest for name, digest in parent_before.items()):
        raise ValueError("source collection changed during activity import")
    atomic_json(
        output / "collection_complete.json",
        {
            "schema": COLLECTION_SCHEMA,
            "path_base": "manifest-directory",
            "collection_id": collection_id,
            "selected": len(members),
            "successful": len(members),
            "failures": [],
            "manifest_sha256": sha(output / "manifest.csv"),
            "selection_sha256": sha(output / "selection.csv"),
            "unavailable_slots_sha256": unavailable,
            "source_collection": portable_path(collection, base=output),
            "source_collection_receipt_sha256": plan["source_collection_receipt_sha256"],
            "source_manifest_sha256": plan["source_manifest_sha256"],
            "source_hashes": source,
            "inherited_quality_control": [
                {key: value for key, value in item.items() if not key.endswith(("_path", "_file"))}
                for item in parent_receipt.get("qc_censors", parent_receipt.get("inherited_quality_control", []))
            ],
            "additional_quality_cutoffs": list(censors),
            "unchanged_npz_preserve_producer": True,
        },
    )
    read_manifest(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--censors", type=Path, help="JSON list of dataset/name/from_update_t/reason/evidence_sha256")
    parser.add_argument("--aggregate", action="store_true", help="also write R/V tables in output/tables")
    parser.add_argument("--include-rescaled", action="store_true", help="optional historical R/q,V/alpha tables")
    args = parser.parse_args(argv)
    censors = read_json(args.censors) if args.censors else []
    adopt(args.input, args.output, censors=censors)
    if args.aggregate:
        aggregate_collection(args.output, args.output / "tables", include_rescaled=args.include_rescaled)


if __name__ == "__main__":
    main()
