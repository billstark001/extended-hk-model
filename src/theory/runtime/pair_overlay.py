"""Versioned, portable pair predictions over immutable microscopic records.

This workflow calls only the public population adapter's ``pair_only`` path.
It byte-copies source evidence and producer documents into a new bulk directory;
it never relabels or overwrites the original microscopic task/result/binding.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np

from common.experiments.lifecycle import session_lock
from common.io.json import atomic_json, fingerprint, read_json, sha
from common.io.records import read_record, write_record
from common.io.references import ResourceRef, resolve_path
from common.runtime.failures import ProtocolError
from theory.parameters import Parameters
from theory.runtime import measure
from theory.runtime.completed import conservation, final_measure_state
from theory.runtime.population import binary_result, population_request
from theory.runtime.records import read_micro
from theory.types import MicroRecord, MicroTask, PairTrace, PredictionTask, SharedPairResult

SCHEMA = "theory-pair-overlay/v1"
PAIR_SCHEMA = "theory-pair-overlay-prediction/v1"
NUMERICAL_FIELDS = frozenset({
    "opinion_method", "quadrature", "moving_representation_version",
    "moving_supports_per_bin", "moving_hk_closure", "moving_structure_mode",
})
PHYSICAL_FIELDS = (
    "dynamics", "recommender", "epsilon", "alpha", "ratio", "degree",
    "recommendations", "population", "dt", "steepness", "opinion_tolerance",
)
INITIALIZATION_FIELDS = (
    "initial_rng", "projection", "network", "physical_dt", "microscopic_initial", "micro_options",
)


def _member(root: Path, path: str | Path) -> Path:
    path = Path(path)
    result = (path if path.is_absolute() else root / path).resolve()
    if not result.is_relative_to(root) or not result.is_file():
        raise ProtocolError("source member must be a file inside its declared root")
    return result


def _ref(root: Path, path: Path) -> dict[str, Any]:
    # Typed manifest refs retain their owner even when EHK_CATALOG is configured.
    reference = ResourceRef(scope="manifest", path=path.relative_to(root).as_posix(),
                            sha256=sha(path), bytes=path.stat().st_size)
    return {"scope": reference.scope, "path": reference.path,
            "sha256": reference.sha256, "bytes": reference.bytes}


def _resolve(root: Path, reference: Mapping[str, Any]) -> Path:
    if reference.get("scope") != "manifest":
        raise ProtocolError("overlay members require manifest-relative references")
    path: Path = resolve_path(reference, base=root)
    if not path.is_relative_to(root):
        raise ProtocolError("overlay member escapes its root")
    return path


def _copy_member(source: Path, target: Path, root: Path) -> dict[str, Any]:
    expected = sha(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha(target) != expected:
            raise ProtocolError("conflicting source evidence at the same portable member")
    else:
        shutil.copyfile(source, target)
    if sha(source) != expected or sha(target) != expected:
        raise ProtocolError("source evidence changed while it was being copied")
    return _ref(root, target)


def _complete_micro(record: Mapping[str, Any]) -> None:
    task, result = record["task"], record["result"]
    if task.get("kind") != "micro":
        raise ProtocolError("overlay sources must be standard MicroRecord tasks")
    p = Parameters(**task["parameters"])
    p.validate()
    if p.dt != 1:
        raise ProtocolError("overlay v1 supports only unit physical dt; source times are never relabeled")
    frames = result.get("frames")
    expected = measure.measure_request("overlay-source-validation", p)["steps"]
    _validate_clock(frames, p, expected, "source microscopic record")
    if any(not np.isfinite(frame[name]) for frame in frames for name in ("exact_node_energy", "exact_edge_energy")):
        raise ProtocolError("source microscopic energy observations are not finite")
    initial_hash = result.get("initial_hash", "")
    if not isinstance(initial_hash, str) or len(initial_hash) != 64 or any(c not in "0123456789abcdef" for c in initial_hash):
        raise ProtocolError("source requires a complete microscopic initial-state SHA256")


def _validate_clock(frames, p, expected: int, label: str) -> None:
    if not frames or frames[0].get("step") != 0 or frames[-1].get("step") != expected:
        raise ProtocolError(label + " lacks its complete initial/terminal observation window")
    previous = -1
    for frame in frames:
        step, time = frame.get("step"), frame.get("time")
        if (isinstance(step, bool) or not isinstance(step, (int, np.integer))
                or not previous < step <= expected
                or isinstance(time, bool) or not isinstance(time, (int, float, np.integer, np.floating))
                or not np.isfinite(time) or not np.isclose(time, step * p.dt, rtol=0, atol=1e-10)):
            raise ProtocolError(label + " has an invalid, repeated or misaligned observation clock")
        previous = int(step)


def _source_producer_chain(path: Path, source, producer) -> Path | None:
    """Bind the declared old producer to evidence authenticated by the micro record."""
    reference = source["result"].get("pair_ref")
    if reference is not None:
        key = reference["key"]
        if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ProtocolError("invalid original shared pair key")
        pair_path = path.parent.parent / "pairs" / (key + ".msgpack.lz4")
        if not pair_path.resolve().is_relative_to(path.parent.parent.resolve()):
            raise ProtocolError("original shared pair escapes its source owner")
        if sha(pair_path) != reference["sha256"]:
            raise ProtocolError("original shared pair content hash differs")
        old_pair = read_record(pair_path)
        if old_pair["task"].get("binding") != producer:
            raise ProtocolError("original shared pair and microscopic producer binding differ")
        return pair_path.resolve()
    embedded = source["task"].get("binding", source.get("binding"))
    if embedded != producer:
        raise ProtocolError("embedded-pair sources require an in-record producer binding; an unrelated binding document is insufficient")
    return None


def _process_identity(task, result, producer_sha256):
    parameters = Parameters(**task["parameters"])
    return fingerprint({"producer": producer_sha256, "initial_hash": result["initial_hash"],
        "physical_parameters": {name: getattr(parameters, name) for name in PHYSICAL_FIELDS},
        "bins": parameters.bins, "horizon": parameters.horizon, "record_tau": parameters.record_tau,
        "selection": task["selection"], "process_seed": task["process_seed"]})


def _target_task(source: MicroTask, changes: Mapping[str, Any]) -> PredictionTask:
    unsupported = set(changes) - NUMERICAL_FIELDS
    if unsupported:
        raise ProtocolError("overlay may change only method/representation/quadrature; physical parameters, B and time windows are fixed")
    old = Parameters(**source["parameters"])
    new = replace(old, **{"opinion_method": "measure_moving", **changes})
    new.validate()
    if any(getattr(old, name) != getattr(new, name) for name in (*PHYSICAL_FIELDS, "bins", "horizon", "record_tau")):
        raise ProtocolError("overlay physical parameters, comparison B and observation window must remain unchanged")
    options = deepcopy(source.get("request_options", {}))
    if any(name.startswith("initial_") for name in options):
        raise ProtocolError("overlay initial state must be regenerated by the shared microscopic generator")
    if options.get("stopping", {}).get("mode", "fixed_steps").strip().lower() != "fixed_steps":
        raise ProtocolError("overlay v1 requires a fixed common observation horizon")
    if "relaxation" in source:
        raise ProtocolError("relaxation overlays need a specific pair eligibility arm")
    target = {**deepcopy(source), "parameters": new.to_dict(), "request_options": options}
    target.pop("micro_stopping", None)
    target.update(kind="pair", execution="pair_only")
    return cast(PredictionTask, target)


def _validate_prediction(result, task, initial_hash: str) -> None:
    if result.get("initial_hash") != initial_hash:
        raise ProtocolError("regenerated complete Xi0 differs from the source microscopic initial_hash")
    if result.get("frames"):
        raise ProtocolError("pair_only returned microscopic evolution frames")
    pair = result.get("pair", {})
    conservation(pair["diagnostics"])
    p = Parameters(**task["parameters"])
    expected = measure.measure_request("overlay-prediction-validation", p)["steps"]
    frames = pair.get("frames", [])
    _validate_clock(frames, p, expected, "overlay prediction")
    if (pair["diagnostics"].get("executed_steps") != expected
            or pair["diagnostics"].get("opinion_method") != p.opinion_method):
        raise ProtocolError("overlay prediction did not complete the source observation horizon")
    for frame in frames:
        if not all(np.isfinite(frame[name]) for name in ("node_energy", "edge_energy")):
            raise ProtocolError("overlay pair energies are not finite")
        has_state = bool(np.asarray(frame.get("rho", [])).size)
        if frame["step"] in (0, expected) and not has_state:
            raise ProtocolError("overlay prediction requires actual initial and final snapshot fields")
        if has_state:
            if p.opinion_method == "measure_moving":
                x, m, e = (np.asarray(frame[name]) for name in ("positions", "rho", "edge"))
                if x.shape != (2 * p.bins,) or m.shape != x.shape or e.size != len(x)**2:
                    raise ProtocolError("overlay pair actual-support dimensions disagree")
                if np.asarray(frame["projected_rho"]).shape != (p.bins,) or np.asarray(frame["projected_edge"]).size != p.bins**2:
                    raise ProtocolError("overlay pair comparison projection disagrees with physical B")
                arrays = {"final_rho": np.asarray(frame["projected_rho"]), "final_edge": np.asarray(frame["projected_edge"]),
                          "final_native_positions": x, "final_native_masses": m, "final_native_edge": e}
            else:
                arrays = {"final_rho": np.asarray(frame["rho"]), "final_edge": np.asarray(frame["edge"])}
            try:
                final_measure_state(arrays, p.to_dict())
            except ValueError as error:
                raise ProtocolError("overlay native/comparison snapshot is invalid: " + str(error)) from error


def create_pair_overlay(
    source_root, record_paths: Iterable, destination, *, binary, pair_build_manifest,
    numerical_changes: Mapping[str, Any] | None = None, source_binding=None,
) -> dict[str, Any]:
    """Copy source evidence and calculate shared new pair predictions only.

    Paths in ``record_paths`` and optional ``source_binding`` are relative to
    ``source_root`` (native absolute arguments inside that root are also valid).
    The default old binding is the standard sibling ``micro/binding.json``.
    B, physical parameters, horizon and recording settings remain fixed in v1.
    """
    source_root, root = Path(source_root).resolve(), Path(destination).resolve()
    if root.is_relative_to(source_root) or source_root.is_relative_to(root):
        raise ProtocolError("overlay and original evidence require separate directory trees")
    if root.exists() and any(root.iterdir()):
        raise ProtocolError("overlay destination must be fresh; original evidence is never overwritten")
    paths = [_member(source_root, p) for p in record_paths]
    if not paths or len(set(paths)) != len(paths):
        raise ProtocolError("provide at least one unique source microscopic record")
    binary, build_path = Path(binary).resolve(), Path(pair_build_manifest).resolve()
    build = read_json(build_path)
    binary_sha = sha(binary)
    if build.get("binary_sha256") != binary_sha:
        raise ProtocolError("pair executable differs from its frozen build producer")
    binding = {"binary_sha256": binary_sha, "request_schema_sha256": sha(Path(measure.__file__)),
               "build_manifest_sha256": sha(build_path), "overlay_schema": PAIR_SCHEMA,
               "population_adapter_sha256": sha(Path(population_request.__code__.co_filename)),
               "overlay_runtime_sha256": sha(Path(__file__))}
    root.mkdir(parents=True, exist_ok=True)
    with session_lock(root / ".control"):
        build_ref = _copy_member(build_path, root / "producers" / "pair-build-manifest.json", root)
        entries, pairs, originals = {}, {}, {}
        process_identities = set()
        for path in paths:
            source = read_record(path)
            _complete_micro(source)
            task, result = cast(MicroTask, source["task"]), source["result"]
            target = _target_task(task, numerical_changes or {})
            binding_path = _member(source_root, source_binding) if source_binding is not None else _member(source_root, path.parent.parent / "binding.json")
            old_producer = read_json(binding_path)
            if not isinstance(old_producer, dict) or not old_producer:
                raise ProtocolError("source microscopic producer binding must be a nonempty document")
            old_pair_path = _source_producer_chain(path, source, old_producer)
            process_identity = _process_identity(task, result, sha(binding_path))
            if process_identity in process_identities:
                raise ProtocolError("duplicate microscopic process; re-encoding or relabeling does not create an independent observation")
            process_identities.add(process_identity)
            source_ref = _copy_member(path, root / "source_snapshot" / path.relative_to(source_root), root)
            old_binding_ref = _copy_member(binding_path, root / "source_snapshot" / binding_path.relative_to(source_root), root)
            originals[path] = source_ref["sha256"]
            originals[binding_path] = old_binding_ref["sha256"]
            old_pair_ref = None
            if old_pair_path is not None:
                old_pair_path = _member(source_root, old_pair_path)
                old_pair_ref = _copy_member(old_pair_path, root / "source_snapshot" / old_pair_path.relative_to(source_root), root)
                originals[old_pair_path] = old_pair_ref["sha256"]
            # The standard reader also verifies old shared-pair identity/Xi0.
            read_micro(path, record=cast(MicroRecord, {"task": task, "result": dict(result)}))
            payload = population_request(target, inspection={"variance": True, "discordant": True})
            request_identity: dict[str, Any] = deepcopy(dict(payload))
            request_identity.pop("id")
            request_identity.pop("process_seed")
            request_identity["kind"] = "pair_only"
            request_identity["request"].pop("request_id")
            identity = {"schema": PAIR_SCHEMA, "initial_hash": result["initial_hash"],
                        "initial_seed": task["initial_seed"], "selection": task["selection"],
                        "parameters": target["parameters"], "request_options": target["request_options"],
                        "initialization": {name: request_identity[name] for name in INITIALIZATION_FIELDS},
                        "runtime_request": request_identity,
                        "binding": binding}
            key = fingerprint(identity)
            pair_task = {"id": key, **identity}
            if key not in pairs:
                prediction = binary_result(binary, {**payload, "id": key, "kind": "pair_only", "process_seed": 0}, None, root)
                _validate_prediction(prediction, target, result["initial_hash"])
                pair_result: SharedPairResult = {"initial_hash": prediction["initial_hash"],
                    "projection_l1": prediction["projection_l1"], "pair": cast(PairTrace, prediction["pair"])}
                pair_path = root / "pairs" / (key + ".msgpack.lz4")
                write_record(pair_path, pair_task, pair_result)
                pairs[key] = {"record": _ref(root, pair_path), "binding": binding,
                              "build_producer": build_ref, "initial_hash": result["initial_hash"]}
            overlay_identity = {"schema": SCHEMA, "micro_source_sha256": source_ref["sha256"],
                                "micro_producer_sha256": old_binding_ref["sha256"], "pair_key": key}
            overlay_id = fingerprint(overlay_identity)
            if overlay_id in entries:
                raise ProtocolError("duplicate microscopic observation; copied aliases are not independent processes")
            entries[overlay_id] = {"identity": overlay_identity, "micro_record": source_ref,
                "micro_producer": old_binding_ref, "original_shared_pair": old_pair_ref,
                "original_source_relative_path": path.relative_to(source_root).as_posix(),
                "original_task_id": task["id"], "pair_key": key,
                "micro_process_fingerprint": process_identity,
                "physical_parameters": {name: getattr(Parameters(**task["parameters"]), name) for name in PHYSICAL_FIELDS},
                "time_alignment": "same physical dt, scaled horizon and record_tau; original micro samples retained unchanged",
                "comparison_bins": task["parameters"]["bins"],
                "numerical_changes": {name: value for name, value in target["parameters"].items()
                                      if task["parameters"].get(name) != value}}
        if sha(binary) != binary_sha or sha(build_path) != binding["build_manifest_sha256"]:
            raise ProtocolError("pair executable or producer changed during overlay generation")
        if any(sha(path) != expected for path, expected in originals.items()):
            raise ProtocolError("original source evidence changed during overlay generation")
        content = {"schema": SCHEMA, "path_base": "overlay manifest directory",
                   "scope": "immutable original micro observations with a separately produced pair prediction",
                   "original_micro_evolution_rerun": False, "pair_execution_kind": "pair_only",
                   "micro_source_copy": "byte-exact portable snapshot; original source files unchanged",
                   "records": entries, "pairs": pairs}
        manifest = {**content, "overlay_fingerprint": fingerprint(content)}
        atomic_json(root / "overlay.json", manifest)
    return manifest


def _read_manifest(root: Path, expected_sha256=None):
    path = root / "overlay.json"
    anchor = sha(path)
    if expected_sha256 is not None and anchor != expected_sha256:
        raise ProtocolError("overlay manifest content hash differs")
    manifest = read_json(path)
    content = {k: v for k, v in manifest.items() if k != "overlay_fingerprint"}
    if (manifest.get("schema") != SCHEMA or fingerprint(content) != manifest.get("overlay_fingerprint")
            or not manifest.get("records") or not manifest.get("pairs")):
        raise ProtocolError("overlay schema/fingerprint or nonempty record/pair set differs")
    if {entry["pair_key"] for entry in manifest["records"].values()} != set(manifest["pairs"]):
        raise ProtocolError("overlay record and prediction membership differ")
    process_ids = [entry["micro_process_fingerprint"] for entry in manifest["records"].values()]
    if len(set(process_ids)) != len(process_ids):
        raise ProtocolError("duplicate microscopic processes in overlay membership")
    if sha(path) != anchor:
        raise ProtocolError("overlay manifest changed while being read")
    return manifest, anchor


def read_pair_overlay(root, overlay_id: str, *, expected_manifest_sha256: str | None = None) -> dict[str, Any]:
    """Resolve a portable analysis view with both original and new producers.

    The old micro task/result is preserved as its own object. It is never
    relabeled with the new pair parameters or treated as newly simulated data.
    """
    root = Path(root).resolve()
    manifest, _ = _read_manifest(root, expected_manifest_sha256)
    entry = manifest["records"][overlay_id]
    if fingerprint(entry["identity"]) != overlay_id:
        raise ProtocolError("overlay record identity differs")
    if (entry["identity"]["micro_source_sha256"] != entry["micro_record"]["sha256"]
            or entry["identity"]["micro_producer_sha256"] != entry["micro_producer"]["sha256"]
            or entry["identity"]["pair_key"] != entry["pair_key"]):
        raise ProtocolError("overlay source/pair references disagree with their identity")
    source_path = _resolve(root, entry["micro_record"])
    producer_path = _resolve(root, entry["micro_producer"])
    explicit_old_pair = None
    if entry.get("original_shared_pair") is not None:
        explicit_old_pair = _resolve(root, entry["original_shared_pair"])
    source = read_record(source_path)
    _complete_micro(source)
    producer = read_json(producer_path)
    implicit_old_pair = _source_producer_chain(source_path, source, producer)
    if explicit_old_pair != implicit_old_pair:
        raise ProtocolError("original shared pair explicit and source-relative references differ")
    read_micro(source_path, record=cast(MicroRecord, {"task": source["task"], "result": dict(source["result"])}))
    key = entry["pair_key"]
    prediction_ref = manifest["pairs"][key]
    prediction = read_record(_resolve(root, prediction_ref["record"]))
    build = read_json(_resolve(root, prediction_ref["build_producer"]))
    identity = {k: v for k, v in prediction["task"].items() if k != "id"}
    if (prediction["task"].get("id") != key or fingerprint(identity) != key
            or identity.get("schema") != PAIR_SCHEMA
            or identity["binding"] != prediction_ref["binding"]
            or prediction_ref["build_producer"]["sha256"] != identity["binding"]["build_manifest_sha256"]
            or build.get("binary_sha256") != identity["binding"]["binary_sha256"]):
        raise ProtocolError("overlay pair identity/producer differs")
    target = _target_task(cast(MicroTask, source["task"]),
                          {name: value for name, value in identity["parameters"].items() if name in NUMERICAL_FIELDS})
    if target["parameters"] != identity["parameters"] or target["request_options"] != identity["request_options"]:
        raise ProtocolError("overlay source and pair physical/observation settings differ")
    expected_payload: dict[str, Any] = dict(population_request(target, inspection={"variance": True, "discordant": True}))
    expected_payload.pop("id")
    expected_payload.pop("process_seed")
    expected_payload["request"].pop("request_id")
    expected_payload["kind"] = "pair_only"
    if (identity["runtime_request"] != expected_payload
            or identity["initialization"] != {name: expected_payload[name] for name in INITIALIZATION_FIELDS}):
        raise ProtocolError("overlay declared settings and frozen population request differ")
    if (identity["initial_hash"] != source["result"]["initial_hash"]
            or prediction_ref["initial_hash"] != identity["initial_hash"]
            or identity["initial_seed"] != source["task"]["initial_seed"]
            or identity["selection"] != source["task"]["selection"]
            or identity["runtime_request"].get("kind") != "pair_only"
            or "process_seed" in identity["runtime_request"]
            or identity["runtime_request"]["init_seed"] != identity["initial_seed"]):
        raise ProtocolError("overlay pair initial-state or execution identity differs")
    p = Parameters(**source["task"]["parameters"])
    if (entry["comparison_bins"] != p.bins or entry["original_task_id"] != source["task"]["id"]
            or entry["micro_process_fingerprint"] != _process_identity(source["task"], source["result"], entry["micro_producer"]["sha256"])
            or entry["physical_parameters"] != {name: getattr(p, name) for name in PHYSICAL_FIELDS}):
        raise ProtocolError("overlay provenance disagrees with the original microscopic task")
    _validate_prediction({**prediction["result"], "frames": None}, target, source["result"]["initial_hash"])
    return {"schema": SCHEMA, "overlay_id": overlay_id, "micro": source,
            "micro_producer": producer, "prediction": prediction,
            "pair_producer": {"binding": identity["binding"], "build_manifest": build},
            "provenance": entry}


def iter_pair_overlay(root):
    """Yield verified dual-producer records for downstream analyses."""
    root = Path(root).resolve()
    manifest, anchor = _read_manifest(root)
    for overlay_id in manifest["records"]:
        yield read_pair_overlay(root, overlay_id, expected_manifest_sha256=anchor)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("create", help="reuse complete microscopic records; execute pair_only only")
    create.add_argument("--source-root", type=Path, required=True)
    create.add_argument("--record", action="append", required=True, help="member relative to source-root; repeat for conditional processes")
    create.add_argument("--source-binding", type=Path)
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--binary", type=Path, required=True)
    create.add_argument("--pair-build-manifest", type=Path, required=True)
    create.add_argument("--method", choices=("measure", "measure_moving"), default="measure_moving")
    create.add_argument("--quadrature", type=int)
    create.add_argument("--moving-representation-version", choices=(
        "moving_moment_v1", "moving_moment_hull_v1", "moving_linear_hull_v1", "moving_moment_source_v1",
    ))
    create.add_argument("--moving-supports-per-bin", type=int, choices=(2,))
    create.add_argument("--moving-hk-closure", choices=("finite_count_gaussian",))
    create.add_argument("--moving-structure-mode", choices=("histogram_l0",))
    verify = sub.add_parser("verify", help="authenticate a relocated overlay without a solver or original source mount")
    verify.add_argument("--overlay", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "create":
        changes = {"opinion_method": args.method}
        if args.quadrature is not None:
            changes["quadrature"] = args.quadrature
        moving_fields = ("moving_representation_version", "moving_supports_per_bin", "moving_hk_closure", "moving_structure_mode")
        for name in moving_fields:
            value = getattr(args, name)
            if value is not None:
                if args.method != "measure_moving":
                    parser.error("moving controls require --method measure_moving")
                changes[name] = value
        manifest = create_pair_overlay(args.source_root, args.record, args.output, binary=args.binary,
            pair_build_manifest=args.pair_build_manifest, source_binding=args.source_binding, numerical_changes=changes)
        print(json.dumps({"schema": SCHEMA, "records": len(manifest["records"]), "shared_predictions": len(manifest["pairs"]),
               "overlay_fingerprint": manifest["overlay_fingerprint"]}))
    else:
        count = sum(1 for _ in iter_pair_overlay(args.overlay))
        print(json.dumps({"schema": SCHEMA, "verified_records": count, "original_micro_evolution_rerun": False}))


if __name__ == "__main__":
    main()
