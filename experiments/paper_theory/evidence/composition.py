"""Compose authenticated observations by scientific part, independently of batches."""

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from common.experiments.plans import dataset_directory, freeze_plan
from common.io.json import atomic_json, fingerprint, sha
from common.io.records import content_fingerprint
from common.runtime.failures import ProtocolError

from .bundle import SCHEMA, Bundle, _portable_entry, export_raw, json_value, write_frames

KINDS = ("measure", "micro", "pair")
STATISTICAL_PROTOCOL = (
    "bootstrap_seed", "bootstrap_samples", "confidence_level", "plateau_window_tau",
    "minimum_plateau_tau", "plateau_relative_tolerance",
)


def parse_source(value):
    """Accept a dataset path or an explicit ``measure|micro|pair=path`` selector."""
    text = str(value)
    prefix, separator, path = text.partition("=")
    kind = prefix if separator and prefix in (*KINDS, "all") else "all"
    root = Path(path if kind != "all" or prefix == "all" and separator else text).expanduser().resolve()
    if kind in ("pair", "all") and (root / "overlay.json").is_file():
        return kind, root
    return kind, dataset_directory(root)


def _replace_paths(value, files, prefix):
    if isinstance(value, dict):
        return {k: _replace_paths(v, files, prefix) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace_paths(v, files, prefix) for v in value]
    if isinstance(value, str) and value in files:
        return prefix + "/" + value
    return value


def _content(value, files):
    if isinstance(value, dict):
        return {k: _content(v, files) for k, v in value.items()}
    if isinstance(value, list):
        return [_content(v, files) for v in value]
    return {"file_sha256": files[value]} if isinstance(value, str) and value in files else value


def _overlay_bundle(source, destination):
    """Adapt the authenticated dual-producer IO view, preserving both identities."""
    from theory.runtime.pair_overlay import iter_pair_overlay

    from .protocol import PROTOCOL

    records, pairs, tasks, bindings, provenance = {}, {}, {}, {}, []
    for view in iter_pair_overlay(source):
        micro, prediction = view["micro"], view["prediction"]
        mt, pt = micro["task"], prediction["task"]
        identifier, p = pt["id"], pt["parameters"]
        bindings["micro"] = view["micro_producer"]
        bindings["pair"] = view["pair_producer"]
        if mt["id"] not in tasks:
            tasks[mt["id"]] = mt
            records[mt["id"]] = {
                **write_frames(destination / "data" / "micro" / mt["id"], micro["result"]["frames"],
                               mt["parameters"]["alpha"], mt["parameters"]["bins"]),
                "kind": "micro", "initial_hash": micro["result"]["initial_hash"],
            }
            provenance.append({"id": mt["id"], "kind": "micro", "path": str(source / view["provenance"]["micro_record"]["path"]),
                               "sha256": view["provenance"]["micro_record"]["sha256"]})
        if identifier not in tasks:
            task = {
                **mt, "id": identifier, "kind": "pair", "execution": "pair_only", "branch": 0, "process_seed": 0,
                "parameters": p, "request_options": pt["request_options"], "source_prediction_task": pt,
            }
            tasks[identifier] = task
            pair = prediction["result"]["pair"]
            entry = {
                **write_frames(destination / "data" / "pair" / identifier, pair["frames"], p["alpha"], p["bins"]),
                "kind": "pair", "initial_hash": prediction["result"]["initial_hash"],
                "diagnostics": pair["diagnostics"], "frames_fingerprint": content_fingerprint(pair["frames"]),
                "trace_metadata": {k: json_value(v) for k, v in pair.items() if k not in ("frames", "diagnostics")},
            }
            records[identifier] = pairs[identifier] = entry
            ref = json.loads((source / "overlay.json").read_text())["pairs"][identifier]["record"]
            provenance.append({"id": identifier, "kind": "pair", "path": str(source / ref["path"]), "sha256": ref["sha256"]})
    if not tasks:
        raise FileNotFoundError("pair overlay has no authenticated observations")
    horizon = max(t["parameters"]["horizon"] for t in tasks.values())
    protocol = {**PROTOCOL, "prefix_taus": [horizon], "main_snapshot_tau": horizon,
                "matched_population": next(iter(tasks.values()))["parameters"]["population"],
                "confidence_radii": sorted({t["parameters"]["epsilon"] for t in tasks.values()})}
    plan = freeze_plan(destination / "plan.json", {
        "schema": 1, "profile": "paired_observations", "analysis_protocol": protocol,
        "tasks": list(tasks.values()), "source_overlay_sha256": sha(source / "overlay.json"),
    })
    files = {p.relative_to(destination).as_posix(): sha(p) for p in (destination / "data").rglob("*.csv*")}
    def portable(value):
        if isinstance(value, dict):
            return {k: portable(v) for k, v in value.items()}
        if isinstance(value, list):
            return [portable(v) for v in value]
        if isinstance(value, str):
            try:
                return Path(value).relative_to(destination).as_posix()
            except ValueError:
                pass
        return value
    atomic_json(destination / "data_manifest.json", {
        "schema": SCHEMA, "plan_fingerprint": plan["plan_fingerprint"], "records": json_value(portable(records)),
        "pairs": json_value(portable(pairs)), "files": files, "provenance": provenance, "bindings": json_value(bindings),
    })
    return Bundle(destination)


def compose_sources(sources, destination, *, force=False):
    """Materialize a portable union; copied evidence never becomes another sample.

    Source plans and producer bindings remain separate. An explicit pair source
    replaces embedded historical predictions for matched comparisons; missing
    matches remain unpaired and are reported, rather than filled from old pairs.
    """
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="ehk-compose-"))
    tasks: dict[str, Any] = {}
    records: dict[str, Any] = {}
    pairs: dict[str, Any] = {}
    files: dict[str, str] = {}
    provenance: list[dict[str, Any]] = []
    descriptors: dict[str, Any] = {}
    signatures: dict[str, str] = {}
    task_sources: dict[str, set[str]] = {}
    protocols: list[dict[str, Any]] = []
    topics: set[str] = set()
    record_bindings: dict[str, Any] = {}
    entry: Any
    explicit_pairs = False
    try:
        selected_sources = sorted(set(parse_source(s) for s in sources), key=lambda x: (x[0], str(x[1])))
        explicit_pairs = any(k == "pair" or (p / "overlay.json").is_file() for k, p in selected_sources)
        for index, (selector, source) in enumerate(selected_sources):
            if source == destination:
                raise ValueError("composition output must differ from every input dataset")
            overlay = (source / "overlay.json").is_file()
            if overlay:
                bundle = _overlay_bundle(source, stage / "i" / str(index))
            elif any((source / kind / "raw").is_dir() for kind in KINDS):
                imported = stage / "i" / str(index)
                export_raw(source, imported, force=force, kinds=None if selector == "all" else {selector},
                           resolve_pairs=not (explicit_pairs or selector == "micro"))
                bundle = Bundle(imported)
            else:
                bundle = Bundle(source)
            manifest = {
                **bundle.manifest, "files": bundle._files,
                "records": {k: _portable_entry(v) for k, v in bundle.manifest["records"].items()},
                "pairs": {k: _portable_entry(v) for k, v in bundle.manifest["pairs"].items()},
            }
            selected_tasks = {t["id"]: t for t in bundle.tasks.values() if selector == "all" or t["kind"] == selector}
            selected_records = {}
            producers = {}
            for identifier, task in selected_tasks.items():
                if identifier not in manifest["records"]:
                    continue
                entry = dict(manifest["records"][identifier])
                if (explicit_pairs or selector == "micro") and task["kind"] == "micro":
                    entry.pop("pair_id", None)
                    entry.pop("pair_diagnostics", None)
                selected_records[identifier] = entry
                producers[identifier] = manifest.get("record_bindings", {}).get(identifier, manifest["bindings"].get(task["kind"]))
            source_id = fingerprint({
                "tasks": {k: {n: v for n, v in t.items() if n != "roles"} for k, t in selected_tasks.items()},
                "records": _content(selected_records, manifest["files"]), "producers": producers,
            })
            prefix = f"data/{source_id[:12]}"
            descriptor = descriptors.setdefault(source_id, {
                "id": source_id, "plan": bundle.plan, "plans": [], "bindings": manifest["bindings"],
                "selectors": [], "locations": [], "tasks": [],
            })
            descriptor["selectors"] = sorted(set((*descriptor["selectors"], selector)))
            descriptor["locations"] = sorted(set((*descriptor["locations"], str(source))))
            if bundle.plan not in descriptor["plans"]:
                descriptor["plans"].append(bundle.plan)
                descriptor["plans"].sort(key=lambda p: p["plan_fingerprint"])
            if not overlay:
                protocols.append(bundle.plan["analysis_protocol"])
            topics.update(bundle.plan.get("research_topics", []))
            for task in selected_tasks.values():
                identifier, kind = task["id"], task["kind"]
                topics.update(r for r in task["roles"] if r in ("scaling", "numerics", "matched", "population"))
                if "effects" in task["roles"]:
                    topics.add("recommendation")
                if kind == "pair":
                    explicit_pairs = True
                scientific_task = {k: v for k, v in task.items() if k != "roles"}
                entry = selected_records.get(identifier)
                content = {k: v for k, v in entry.items() if k not in ("pair_id", "pair_diagnostics")} if entry is not None else None
                signature = fingerprint({
                    "record": _content(content, manifest["files"]), "producer": producers.get(identifier),
                })
                if identifier in tasks:
                    if {k: v for k, v in tasks[identifier].items() if k != "roles"} != scientific_task:
                        raise ProtocolError(f"conflicting scientific specification for task {identifier}")
                    if identifier in records and entry is not None and signatures[identifier] != signature:
                        raise ProtocolError(f"conflicting evidence or producers for task {identifier}")
                    tasks[identifier]["roles"] = sorted(set((*tasks[identifier]["roles"], *task["roles"])))
                else:
                    tasks[identifier] = {**task, "roles": list(task["roles"])}
                    task_sources[identifier] = set()
                descriptor["tasks"] = sorted(set((*descriptor["tasks"], identifier)))
                if entry is None:
                    continue
                task_sources[identifier].add(source_id)
                if identifier in records:
                    continue
                signatures[identifier] = signature
                record_bindings[identifier] = producers[identifier]
                records[identifier] = _replace_paths(entry, manifest["files"], prefix)
                pair_id = entry.get("pair_id") if kind == "micro" else identifier if kind == "pair" else None
                if pair_id is not None:
                    candidate = _replace_paths(manifest["pairs"][pair_id], manifest["files"], prefix)
                    if pair_id in pairs and _content(pairs[pair_id], files) != _content(candidate, {
                        prefix + "/" + name: digest for name, digest in manifest["files"].items()
                    }):
                        raise ProtocolError("shared pair identity has conflicting content")
                    pairs[pair_id] = candidate
                for item in manifest["provenance"]:
                    if item["id"] in (identifier, pair_id):
                        provenance.append({**item, "source_id": source_id})
            def referenced(value):
                if isinstance(value, dict):
                    return set().union(*(referenced(v) for v in value.values()))
                if isinstance(value, list):
                    return set().union(*(referenced(v) for v in value))
                return {value} if isinstance(value, str) and value in manifest["files"] else set()

            selected_files = set()
            for task in selected_tasks.values():
                if task["id"] in selected_records:
                    entry = selected_records[task["id"]]
                    selected_files.update(referenced(entry))
                    if "pair_id" in entry:
                        selected_files.update(referenced(manifest["pairs"][entry["pair_id"]]))
            # Only selected observations are copied, and each is authenticated.
            for name in sorted(selected_files):
                digest = manifest["files"][name]
                portable = prefix + "/" + name
                target = stage / portable
                if portable in files and files[portable] != digest:
                    raise ProtocolError("source storage prefix collides with different CSV content")
                if portable not in files:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(bundle.path(name), target)
                    files[portable] = digest
        if not tasks or not records:
            raise FileNotFoundError("composition needs at least one selected completed observation")
        if not protocols:
            protocols = [bundle.plan["analysis_protocol"]]
        protocols.sort(key=fingerprint)
        protocol = dict(protocols[0])
        for other in protocols[1:]:
            if any(protocol.get(k) != other.get(k) for k in STATISTICAL_PROTOCOL):
                raise ProtocolError("source statistical analysis protocols differ")
        protocol["prefix_taus"] = sorted({float(t) for p in protocols for t in p.get("prefix_taus", [])})
        protocol["confidence_radii"] = sorted({t["parameters"]["epsilon"] for t in tasks.values()})
        if any("numerics" in t["roles"] for t in tasks.values()) and len({fingerprint(p.get("numerical_baseline")) for p in protocols}) > 1:
            raise ProtocolError("source numerical baselines differ; analyze numerical controls separately")
        if len({p.get("main_snapshot_tau") for p in protocols}) > 1:
            protocol["main_snapshot_tau"] = None
        if len({p.get("matched_population") for p in protocols}) > 1:
            protocol["matched_population"] = None
        plan = freeze_plan(destination / "plan.json", {
            "schema": 1, "profile": "composed", "research_topics": sorted(topics),
            "analysis_protocol": protocol, "tasks": [tasks[k] for k in sorted(tasks)],
            "source_plans": sorted({p["plan_fingerprint"] for d in descriptors.values() for p in d["plans"]}),
        })
        for descriptor in descriptors.values():
            descriptor["tasks"].sort()
        composition = {
            "schema": 1, "sources": [descriptors[k] for k in sorted(descriptors)],
            "task_sources": {k: sorted(v) for k, v in sorted(task_sources.items())},
            "explicit_pair_sources": explicit_pairs,
            "sample_policy": "identical task/content/producer copies count once; producer cohorts remain distinct",
        }
        data = destination / "data"
        if data.exists():
            shutil.rmtree(data)
        shutil.move(str(stage / "data"), str(data))
        atomic_json(destination / "composition.json", composition)
        atomic_json(destination / "data_manifest.json", {
            "schema": SCHEMA, "plan_fingerprint": plan["plan_fingerprint"], "records": records,
            "pairs": pairs, "files": files, "provenance": provenance,
            "bindings": {k: v["bindings"] for k, v in sorted(descriptors.items())},
            "source_bindings": {k: v["bindings"] for k, v in sorted(descriptors.items())},
            "task_sources": composition["task_sources"], "explicit_pair_sources": explicit_pairs,
            "record_bindings": record_bindings,
            "composition_sha256": sha(destination / "composition.json"),
            "reused_records": 0,
        })
        return destination
    finally:
        shutil.rmtree(stage)
