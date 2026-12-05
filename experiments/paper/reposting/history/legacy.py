"""Authenticated import of the pilot's real gzip-JSONL observations, not its code."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from common.io.json import fingerprint, read_json, sha
from common.io.references import portable_path, resolve_path
from common.runtime.failures import ProtocolError
from ehk.metrics.protocol import METRIC_PROTOCOL

from . import design


def smp_source_files(binding):
    """Normalize the actual SMP production-source contract, not transport bytes."""
    files = binding.get("inputs", {}).get("source_files")
    if not isinstance(files, dict) or not files:
        raise ProtocolError("producer binding lacks the actual SMP source files")
    normalized = {}
    for name, digest in files.items():
        if not isinstance(name, str) or not isinstance(digest, str):
            raise ProtocolError("invalid SMP source file identity")
        path = name.replace("\\", "/")
        if (
            not path
            or path.startswith("/")
            or ":" in path
            or any(part in ("", ".", "..") for part in path.split("/"))
            or len(digest) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in digest)
        ):
            raise ProtocolError("invalid SMP source file identity")
        if path in normalized and normalized[path] != digest.lower():
            raise ProtocolError("conflicting normalized SMP source file identities")
        normalized[path] = digest.lower()
    if not {"go.mod", "go.sum"}.issubset(normalized):
        raise ProtocolError("SMP source contract omits its module manifests")
    return dict(sorted(normalized.items()))


def measurement_contract(protocol, input_identity=None):
    """Read recorded scientific methods and comparable canonical source hashes.

    Old audit and new public transports have different implementation files.
    Their transport hashes remain provenance; only explicitly recorded,
    semantically corresponding metric/numerics/observable/AUC hashes enter this
    compatibility contract.  Absent historical proof is never manufactured.
    """
    if not isinstance(protocol, dict) or not isinstance(protocol.get("numerical_protocol"), dict):
        raise ProtocolError("producer lacks its recorded measurement numerical protocol")
    if not protocol["numerical_protocol"]:
        raise ProtocolError("producer has an empty measurement numerical protocol")
    # Round-trip only the JSON scientific contract, without assigning defaults.
    contract = dict(numerical_protocol=json.loads(json.dumps(protocol["numerical_protocol"], allow_nan=False)))
    if "method" in protocol:
        if not isinstance(protocol["method"], dict):
            raise ProtocolError("invalid recorded measurement method contract")
        contract["method"] = json.loads(json.dumps(protocol["method"], allow_nan=False))
    provenance = protocol.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ProtocolError("invalid measurement provenance")
    sources = {}

    def add(name, value):
        if value is None:
            return
        if name in ("metric_sources", "numerics_sources"):
            if not isinstance(value, dict):
                raise ProtocolError("invalid canonical measurement source hashes")
            normalized = {}
            for path, digest in value.items():
                if not isinstance(path, str):
                    raise ProtocolError("invalid canonical measurement source path")
                digest = validate_digest(digest)
                path = path.replace("\\", "/")
                if path in normalized and normalized[path] != digest:
                    raise ProtocolError("conflicting canonical measurement source hashes")
                normalized[path] = digest
            if name in sources:
                for path, digest in normalized.items():
                    if path in sources[name] and sources[name][path] != digest:
                        raise ProtocolError("conflicting canonical measurement source hashes")
                sources[name].update(normalized)
            else:
                sources[name] = normalized
            return
        digest = validate_digest(value)
        if name in sources and sources[name] != digest:
            raise ProtocolError("conflicting canonical measurement source hashes")
        sources[name] = digest

    def validate_digest(value):
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in value)
        ):
            raise ProtocolError("invalid canonical measurement source hash")
        return value.lower()

    for name, value in (
        ("metric_sources", protocol.get("source_files")),
        ("metric_sources", protocol.get("metric_sources")),
        ("metric_sources", provenance.get("metric_sources")),
        ("numerics_sources", protocol.get("numerics_sources")),
        ("numerics_sources", provenance.get("numerics_sources")),
        ("observable_source_sha256", protocol.get("observable_sources")),
        ("observable_source_sha256", protocol.get("observable_source_sha256")),
        ("observable_source_sha256", provenance.get("observable_source_sha256")),
        ("figure5_auc_source_sha256", protocol.get("figure5_auc_source_sha256")),
        ("figure5_auc_source_sha256", provenance.get("figure5_auc_source_sha256")),
        ("figure5_auc_source_sha256", (input_identity or {}).get("figure5_auc_source_sha256")),
    ):
        add(name, value)
    if sources:
        contract["canonical_sources"] = sources
    return contract


def merge_measurement_contracts(contracts):
    """Require shared evidence to agree, retaining the union of recorded proof."""
    merged = None
    for contract in contracts:
        if contract is None:
            continue
        if merged is None:
            merged = json.loads(json.dumps(contract, allow_nan=False))
            continue
        if merged["numerical_protocol"] != contract["numerical_protocol"]:
            raise ProtocolError("incompatible measurement numerical protocols")
        for field, value in contract.get("method", {}).items():
            methods = merged.setdefault("method", {})
            if field in methods and methods[field] != value:
                raise ProtocolError("incompatible measurement method contracts")
            methods[field] = value
        for component, value in contract.get("canonical_sources", {}).items():
            sources = merged.setdefault("canonical_sources", {})
            if component in ("metric_sources", "numerics_sources"):
                combined = sources.setdefault(component, {})
                for path, digest in value.items():
                    if path in combined and combined[path] != digest:
                        raise ProtocolError(f"incompatible canonical measurement source: {component}/{path}")
                    combined[path] = digest
            elif component in sources and sources[component] != value:
                raise ProtocolError(f"incompatible canonical measurement source: {component}")
            else:
                sources[component] = value
    return merged


def source_cases(source, plan):
    """Map normalized formal tasks to the two original immutable producer studies."""
    source = resolve_path(source, base=Path.cwd())
    campaign = read_json(source / "campaign.json")
    cases, studies = {}, {}
    for policy in plan["parameters"]["policies"]:
        folder = source if policy == "StructureM9" else source / "algorithms/opinionm9"
        study = read_json(folder / "study.json")
        identity = campaign["components"][policy]
        if sha(folder / "study.json") != identity["study_sha256"]:
            raise ProtocolError("legacy study no longer matches its campaign identity")
        protocol = study["measurement"]
        if (
            protocol.get("numerical_protocol") != asdict(METRIC_PROTOCOL)
            or protocol.get("protocol") != "canonical_adaptive_B4081_endpoint_completed_v1"
        ):
            raise ProtocolError("legacy measurement protocol is not compatible with the adopted measurements")
        measurement_contract(protocol, study.get("input_identity"))
        config = study["config"]
        for name, expected in (
            ("nodes", "nodes"),
            ("epsilon", "epsilon"),
            ("max_steps", "max_steps"),
            ("namespace", "seed_namespace"),
            ("replicates", "replicates"),
            ("expected_initial_outdegree", "expected_initial_outdegree"),
            ("recommendations", "recommendations"),
            ("noise_std", "noise_std"),
            ("random_mix_rate", "random_mix_rate"),
            ("structure_cache", "structure_cache"),
        ):
            if name not in config or config[name] != plan["parameters"][expected]:
                raise ProtocolError(f"legacy producer differs from the declared design: {name}")
        if type(config["structure_cache"]) is not bool:
            raise ProtocolError("legacy producer structure_cache must be explicitly boolean")
        stop = {
            name: plan["parameters"][name]
            for name in ("stable_updates", "maximum_opinion_change_below", "successful_rewires_below")
        }
        if config.get("natural_stop") != stop:
            raise ProtocolError("legacy producer differs from the declared natural_stop contract")
        smp_source_files(study["build"])
        if {task.get("policy", config.get("policy", "StructureM9")) for task in study["tasks"]} != {policy}:
            raise ProtocolError("legacy component contains a different recommendation policy")
        indexed = {}
        for task in study["tasks"]:
            key = (task["alpha"], task["q"], task["p"], task["history"], task["replicate"])
            if key in indexed:
                raise ProtocolError("duplicate legacy task coordinates")
            indexed[key] = task
        targets = [task for task in plan["tasks"] if task["policy"] == policy]
        if len(indexed) != len(targets):
            raise ProtocolError("legacy task coverage differs from the formal plan")
        studies[policy] = study
        for task in targets:
            key = (task["alpha"], task["q"], task["p"], task["history"], task["replicate"])
            original = indexed.get(key)
            if original is None:
                raise ProtocolError(f"missing legacy task: {task['id']}")
            if Path(original["id"]).name != original["id"]:
                raise ProtocolError("legacy task path escapes its producer directory")
            expected = design.fixture(plan, task["replicate"])
            if study["fixtures"][str(task["replicate"])] != fingerprint(expected):
                raise ProtocolError("legacy fixture differs from the formal initialization protocol")
            cases[task["id"]] = dict(
                directory=str(folder / "runs" / original["id"]),
                original_task=original,
                study_fingerprint=fingerprint(study),
                producer=dict(
                    study_path=str(folder / "study.json"),
                    study_sha256=sha(folder / "study.json"),
                    study_fingerprint=fingerprint(study),
                    original_task_id=original["id"],
                    original_task_binding=fingerprint(dict(study_sha256=fingerprint(study), task=original)),
                    binary_sha256=study["build"]["binary_sha256"],
                    measurement=protocol,
                    input_identity=study["input_identity"],
                ),
            )
    values = list(studies.values())
    if any(
        s["build"] != values[0]["build"]
        or s["measurement"] != values[0]["measurement"]
        or s["fixtures"] != values[0]["fixtures"]
        for s in values[1:]
    ):
        raise ProtocolError("legacy policy components do not share a producer, metrics and initialization")
    return cases


def authenticated_source(case, *, verify_raw=False, include_payload=False):
    """Validate small files and the producer's raw identity; optionally rehash gzip."""
    folder = resolve_path(case["directory"], base=Path.cwd())
    receipt = read_json(folder / "receipt.json")
    if receipt.get("binding_sha256") != case["producer"]["original_task_binding"]:
        raise ProtocolError("legacy receipt belongs to another producer/task")
    simulation = read_json(folder / "simulation.json")
    if simulation.get("binding_sha256") != receipt["binding_sha256"]:
        raise ProtocolError("legacy simulation/measurement bindings disagree")
    required = {"request.json", "measurements.json", "history.jsonl.gz"}
    if not required.issubset(receipt.get("files", {})):
        raise ProtocolError("legacy completion receipt omits required records")
    payload = {}
    for name in ("request.json", "measurements.json"):
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != receipt["files"][name]:
            raise ProtocolError(f"legacy file changed: {folder / name}")
        if include_payload:
            payload[name] = json.loads(data)
    raw = folder / "history.jsonl.gz"
    if not raw.is_file() or raw.stat().st_size == 0:
        raise ProtocolError("legacy raw history is unavailable")
    if (
        simulation["files"].get("request.json") != receipt["files"]["request.json"]
        or simulation["files"].get("history.jsonl.gz") != receipt["files"]["history.jsonl.gz"]
    ):
        raise ProtocolError("legacy raw/request identities disagree")
    if verify_raw and sha(raw) != receipt["files"]["history.jsonl.gz"]:
        raise ProtocolError("legacy gzip history changed")
    identity = dict(
        producer=case["producer"],
        receipt_sha256=sha(folder / "receipt.json"),
        simulation_receipt_sha256=sha(folder / "simulation.json"),
        files=receipt["files"],
        raw_size_bytes=raw.stat().st_size,
    )
    return identity, payload


def source_identity_content(identity):
    """Separate authenticated producer bytes from its historical machine location."""
    content = deepcopy(identity)
    content.get("producer", {}).pop("study_path", None)
    return content


def import_record(case, task, plan, *, verify_raw=False, destination=None):
    identity, payload = authenticated_source(case, verify_raw=verify_raw, include_payload=True)
    request, measured = payload["request.json"], payload["measurements.json"]
    if request != design.request(plan, task):
        raise ProtocolError("legacy request differs from the formal task, policy, fixture or seeds")
    actual = measured["initial"]
    physical = actual["initial"]
    if any(physical[name] != request["fixture"][name] for name in ("nodes", "edges", "opinions")):
        raise ProtocolError("legacy actual initial state differs from the requested fixture")
    summary = measured["summary"]
    if (
        fingerprint(physical) != summary["initial_physical_sha256"]
        or fingerprint(actual["initial_rng"]) != summary["initial_rng_sha256"]
    ):
        raise ProtocolError("legacy actual initialization certificates changed")
    indices = np.asarray(
        [[r["step"], r["ip"], r["is_index"], r["ih"]] for r in measured["trajectories"]], dtype=np.float64
    )
    degree_values = np.asarray([[r["node"], r["indegree"], r["outdegree"]] for r in measured["degrees"]])
    if not np.isfinite(degree_values).all() or not np.equal(degree_values, np.floor(degree_values)).all():
        raise ProtocolError("legacy degree observations must be exact integers")
    degrees = degree_values.astype(np.int64)
    if len(degrees) != plan["parameters"]["nodes"]:
        raise ProtocolError("legacy population size changed")
    raw_path = resolve_path(case["directory"], base=Path.cwd()) / "history.jsonl.gz"
    if destination is not None:
        identity = deepcopy(identity)
        producer = identity["producer"]
        producer["study_path"] = portable_path(
            resolve_path(producer["study_path"], base=Path.cwd()), base=Path(destination)
        )
    return dict(
        summary=summary,
        indices=indices,
        degrees=degrees,
        raw=dict(
            format="smp-history-jsonl-gzip-v1",
            path=str(raw_path) if destination is None else portable_path(raw_path, base=Path(destination)),
            **({} if destination is None else {"path_base": "dataset"}),
            sha256=identity["files"]["history.jsonl.gz"],
            bytes=identity["raw_size_bytes"],
        ),
        provenance=dict(
            kind="adopted-exploratory-pilot",
            source_identity=identity,
            raw_validation="sha256-rehashed"
            if verify_raw
            else "producer SHA, presence and size; not rehashed on import",
            original_timing_preserved=True,
        ),
    )
