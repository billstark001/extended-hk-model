"""Explicit adapters for previously authenticated frozen pathway cohorts."""

import math
from pathlib import Path

from common.io.json import read_json


def matched_pathways(selected, plan_path, identity_receipt_path):
    """Reuse the matched24 certificate without re-opening simulation archives."""
    from common.io.json import sha

    plan_path, identity_receipt_path = Path(plan_path), Path(identity_receipt_path)
    plan, receipt = read_json(plan_path), read_json(identity_receipt_path)
    if receipt.get("status") != "passed" or receipt.get("original_frozen_plan_sha256") != sha(plan_path):
        raise ValueError("matched pathway identity receipt is not bound to this frozen plan")

    def key(row):
        return row["dataset"], row["run_id"]

    specs = {key(row): row for row in plan["records"]}
    evidence = {key(row): row for row in receipt["details"]}
    requested = {key(row): row for row in selected}
    if (
        len(specs) != len(plan["records"])
        or len(evidence) != len(receipt["details"])
        or len(requested) != len(selected)
    ):
        raise ValueError("duplicate matched pathway identity")
    if not set(requested) <= set(specs) or set(specs) != set(evidence):
        raise ValueError("selected runs are not a subset of the authenticated matched plan")
    joined = {}
    for identity, row in requested.items():
        spec, detail = specs[identity], evidence[identity]
        for field in ("policy", "p", "alpha", "q", "replicate", "history"):
            if row.get(field) != spec[field]:
                raise ValueError("selected matched design differs from frozen plan: " + field)
        if row.get("source_fingerprint_at_selection") != spec["source_fingerprint_at_selection"]:
            raise ValueError("matched selected-file identity differs from frozen plan")
        if (
            type(spec.get("metric_revision")) is not int
            or spec["metric_revision"] != 6
            or not math.isfinite(float(spec["I_w"]))
            or not isinstance(spec.get("formal_source_fingerprint"), str)
            or not spec["formal_source_fingerprint"]
            or detail["source_stat_files"] != len(spec["source_fingerprint_at_selection"])
            or detail["formal_source_fingerprint"] != spec["formal_source_fingerprint"]
            or detail["terminal_updates"] != spec["expected_completed_updates"]
            or float(detail["I_w"]) != float(spec["I_w"])
        ):
            raise ValueError("matched pathway evidence contradicts its frozen physical-source identity")
        pathway = "PbS" if float(spec["I_w"]) < 0.6 else "SbP"
        if spec["pathway_group"] != pathway or detail["pathway"] != pathway or row.get("pathway", pathway) != pathway:
            raise ValueError("matched pathway classification contradicts certified I_w")
        joined[identity] = dict(
            dataset=identity[0],
            run_id=identity[1],
            pathway=pathway,
            **{field: spec[field] for field in ("policy", "p", "alpha", "q", "replicate", "history")},
            I_w=float(spec["I_w"]),
            identity_match=True,
            metric_revision=6,
            certified_source_terminal=detail["terminal_updates"],
        )
    return joined, dict(
        selected=len(joined),
        adapter="authenticated_matched_plan",
        matched_plan_sha256=sha(plan_path),
        matched_identity_receipt_sha256=sha(identity_receipt_path),
        mapping="Authenticated revision-6 I_w < .6 PbS; otherwise SbP",
        source_identity="Prior matched physical-source certification; current scanner stat checks retained; no new payload hashes",
        scientific_scope="Endpoint-selected descriptive pathways; replicate number does not certify identical initial state or random stream",
    )
