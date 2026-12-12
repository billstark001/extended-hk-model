"""Fresh N24 native gate for immutable-micro / pair-only overlay reuse."""

from __future__ import annotations

import argparse
import shutil
from copy import deepcopy
from pathlib import Path
from typing import cast
from unittest.mock import patch

from common.io.json import atomic_json, fingerprint, read_json, sha
from common.io.records import content_fingerprint, read_record, write_record
from common.runtime.failures import ProtocolError
from theory.parameters import Parameters
from theory.runtime import pair_overlay
from theory.runtime.task_adapters import PopulationAdapter
from theory.types import MicroTask


def run(directory, *, binary, pair_build_manifest):
    """Generate small standard source records, then reuse them without stepping micro."""
    root, binary, build = Path(directory).resolve(), Path(binary).resolve(), Path(pair_build_manifest).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("gate directory must be fresh")
    root.mkdir(parents=True, exist_ok=True)
    producer = read_json(build)
    if producer["binary_sha256"] != sha(binary):
        raise ValueError("gate executable differs from its frozen producer")
    source = root / "source"
    adapter = PopulationAdapter(source / "micro" / "raw", binary)
    p = Parameters(dynamics="deffuant", recommender="opinion_random", steepness=4,
                   population=24, degree=3, recommendations=4, bins=9, quadrature=3,
                   alpha=.2, ratio=2, horizon=.4, record_tau=.2)
    tasks = []
    for branch in range(2):
        spec = {"kind": "micro", "parameters": p.to_dict(), "request_options": {"snapshot_taus": [0, .2, .4]},
                "initial": 0, "initial_seed": 17003, "process_seed": 24000 + branch,
                "branch": branch, "selection": "weighted", "roles": ["population"]}
        tasks.append({**spec, "id": "micro_" + fingerprint(spec)[:20]})
    original_results = {}
    for task in tasks:
        result = adapter.compute_result(cast(MicroTask, task))
        adapter.save_result(task, result)
        original_results[task["id"]] = content_fingerprint(result["frames"])
    before = {path.relative_to(source).as_posix(): sha(path) for path in source.rglob("*") if path.is_file()}
    record_paths = [Path("micro/raw") / (task["id"] + ".msgpack.lz4") for task in tasks]
    actual_binary_result = pair_overlay.binary_result
    calls = []

    def observed_pair_only(binary_path, payload, store, local):
        if payload["kind"] != "pair_only":
            raise AssertionError("overlay attempted microscopic evolution")
        calls.append({"kind": payload["kind"], "process_seed": payload["process_seed"],
                      "initial_seed": payload["init_seed"], "id": payload["id"]})
        return actual_binary_result(binary_path, payload, store, local)

    overlay_root = root / "overlay"
    with patch.object(pair_overlay, "binary_result", observed_pair_only):
        manifest = pair_overlay.create_pair_overlay(source, record_paths, overlay_root,
            binary=binary, pair_build_manifest=build)
    positive_calls = len(calls)
    if positive_calls != 1 or len(manifest["pairs"]) != 1:
        raise AssertionError("conditional processes did not share one new deterministic pair")
    initial_hashes = set()
    for view in pair_overlay.iter_pair_overlay(overlay_root):
        task = view["micro"]["task"]
        if content_fingerprint(view["micro"]["result"]["frames"]) != original_results[task["id"]]:
            raise AssertionError("original continuous microscopic observations changed")
        initial_hashes.add(view["prediction"]["result"]["initial_hash"])
        if view["prediction"]["result"]["initial_hash"] != view["micro"]["result"]["initial_hash"]:
            raise AssertionError("native complete Xi0 was not shared")
    if len(initial_hashes) != 1:
        raise AssertionError("conditional process starts differ")
    after = {path.relative_to(source).as_posix(): sha(path) for path in source.rglob("*") if path.is_file()}
    if before != after:
        raise AssertionError("overlay modified original evidence")

    # Deliberately corrupt only a separate negative-control clone, never source.
    wrong_source = root / "wrong-initial-source"
    wrong_record = deepcopy(read_record(source / record_paths[0]))
    wrong_record["result"]["initial_hash"] = "0" * 64
    old_key = wrong_record["result"]["pair_ref"]["key"]
    old_pair = read_record(source / "micro" / "pairs" / (old_key + ".msgpack.lz4"))
    old_pair["result"]["initial_hash"] = "0" * 64
    wrong_pair_path = wrong_source / "micro" / "pairs" / (old_key + ".msgpack.lz4")
    write_record(wrong_pair_path, old_pair["task"], old_pair["result"])
    wrong_record["result"]["pair_ref"]["sha256"] = sha(wrong_pair_path)
    write_record(wrong_source / record_paths[0], wrong_record["task"], wrong_record["result"])
    (wrong_source / "micro").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "micro" / "binding.json", wrong_source / "micro" / "binding.json")
    rejected = None
    with patch.object(pair_overlay, "binary_result", observed_pair_only):
        try:
            pair_overlay.create_pair_overlay(wrong_source, record_paths[:1], root / "wrong-initial-overlay",
                binary=binary, pair_build_manifest=build)
        except ProtocolError as error:
            rejected = str(error)
    if rejected is None or "complete Xi0 differs" not in rejected:
        raise AssertionError("native wrong-Xi0 control was not rejected")

    relocated = root / "relocated-overlay"
    shutil.copytree(overlay_root, relocated)
    detached_source = root / "source-offline"
    if not all(path.is_relative_to(root) for path in (source, detached_source, relocated)):
        raise AssertionError("gate relocation escaped its fresh directory")
    source.rename(detached_source)
    verified = list(pair_overlay.iter_pair_overlay(relocated))
    if len(verified) != 2:
        raise AssertionError("portable overlay requires the original source mount")
    report = {
        "schema": "theory-pair-overlay-native-gate/v1", "population": 24, "dynamics": "deffuant",
        "horizon_tau": .4, "steps": 2, "source_micro_records": 2,
        "source_micro_generation": "fresh standard PopulationAdapter records; generated only to establish this gate input",
        "overlay_micro_evolution_calls": 0, "successful_overlay_pair_only_calls": positive_calls,
        "negative_control_pair_only_calls": len(calls) - positive_calls,
        "shared_new_pairs": len(manifest["pairs"]), "native_initial_hashes": sorted(initial_hashes),
        "original_source_files_before": before, "original_source_files_after": after,
        "original_source_unchanged": before == after, "original_continuous_micro_energy_frames_unchanged": True,
        "wrong_complete_Xi0_rejected": rejected,
        "negative_control_scope": "only a separate source clone had its initial_hash deliberately replaced; original evidence unchanged",
        "relocated_without_source_mount_verified_records": len(verified),
        "overlay_manifest_sha256": sha(relocated / "overlay.json"),
        "overlay_fingerprint": manifest["overlay_fingerprint"],
        "pair_only_requests": calls, "pair_build_manifest_sha256": sha(build),
        "pair_binary_sha256": sha(binary), "pair_producer": producer,
        "source_code_sha256": {"pair_overlay.py": sha(Path(pair_overlay.__file__)),
                               "pair_overlay_gate.py": sha(Path(__file__))},
        "scope": "fresh short native reuse gate, not historical-data adoption or long-horizon prediction validation",
    }
    atomic_json(root / "summary.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--pair-build-manifest", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.output, binary=args.binary, pair_build_manifest=args.pair_build_manifest)
    print({"source_records": report["source_micro_records"], "shared_new_pairs": report["shared_new_pairs"],
           "micro_evolution_during_reuse": report["overlay_micro_evolution_calls"],
           "relocated_records": report["relocated_without_source_mount_verified_records"]})


if __name__ == "__main__":
    main()
