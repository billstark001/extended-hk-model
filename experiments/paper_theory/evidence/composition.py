"""Compose authenticated SQLite observations by scientific part, independently of batches."""

import json
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

from common.experiments.lifecycle import session_lock
from common.experiments.plans import dataset_directory, freeze_plan
from common.io.json import atomic_json, fingerprint, sha
from common.io.records import content_fingerprint
from common.io.tables import csv_rows, parse_csv_scalar
from common.runtime.failures import ProtocolError
from common.storage.documents import DocumentStore
from common.storage.sqlite_lifecycle import backup_database

from .bundle import SCHEMA, Bundle, export_raw, json_value
from .storage import DATABASE, ObservationStore, write_frames, write_matrices, write_series, write_structured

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


def _overlay_bundle(source, destination):
    """Import the authenticated dual-producer scientific IO view into documents."""
    from theory.runtime.pair_overlay import iter_pair_overlay

    from .protocol import PROTOCOL

    records, pairs, tasks, bindings, provenance = {}, {}, {}, {}, []
    with ObservationStore(destination / DATABASE) as store:
        for view in iter_pair_overlay(source):
            micro, prediction = view["micro"], view["prediction"]
            mt, pt = micro["task"], prediction["task"]
            identifier, p = pt["id"], pt["parameters"]
            bindings["micro"] = view["micro_producer"]
            bindings["pair"] = view["pair_producer"]
            if mt["id"] not in tasks:
                tasks[mt["id"]] = mt
                records[mt["id"]] = {
                    **write_frames(store, micro["result"]["frames"], mt["parameters"]["alpha"], mt["parameters"]["bins"]),
                    "kind": "micro", "initial_hash": micro["result"]["initial_hash"],
                }
                provenance.append({"id": mt["id"], "kind": "micro",
                                   "path": str(source / view["provenance"]["micro_record"]["path"]),
                                   "sha256": view["provenance"]["micro_record"]["sha256"]})
            if identifier not in tasks:
                tasks[identifier] = {
                    **mt, "id": identifier, "kind": "pair", "execution": "pair_only", "branch": 0, "process_seed": 0,
                    "parameters": p, "request_options": pt["request_options"], "source_prediction_task": pt,
                }
                pair = prediction["result"]["pair"]
                records[identifier] = pairs[identifier] = {
                    **write_frames(store, pair["frames"], p["alpha"], p["bins"]),
                    "kind": "pair", "initial_hash": prediction["result"]["initial_hash"],
                    "diagnostics": json_value(pair["diagnostics"]),
                    "frames_fingerprint": content_fingerprint(pair["frames"]),
                    "trace_metadata": {k: json_value(v) for k, v in pair.items() if k not in ("frames", "diagnostics")},
                }
                ref = json.loads((source / "overlay.json").read_text())["pairs"][identifier]["record"]
                provenance.append({"id": identifier, "kind": "pair", "path": str(source / ref["path"]),
                                   "sha256": ref["sha256"]})
        documents = dict(store.digests)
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
    atomic_json(destination / "data_manifest.json", {
        "schema": SCHEMA, "database": DATABASE, "plan_fingerprint": plan["plan_fingerprint"],
        "records": records, "pairs": pairs, "documents": documents, "provenance": provenance, "bindings": json_value(bindings),
    })
    return Bundle(destination)


def _import_legacy_entry(bundle, entry, parameters, store):
    """Read archived CSV once at the scientific IO boundary, without exporting new CSV."""
    if entry.get("kind") == "measure":
        series = []
        for name in entry["series"]:
            rows = list(csv_rows(bundle.path(name)))
            if not rows:
                raise ProtocolError("legacy measure series is empty")
            columns = {key: np.asarray([parse_csv_scalar(row[key]) for row in rows]) for key in rows[0]}
            series.append(write_series(store, columns))
        return {
            **entry, "series": series,
            "arrays": write_matrices(store, bundle.matrices(entry["arrays"]), parameters["bins"]),
            "structured": write_structured(store, {
                name: values for name, values in bundle.structured(entry.get("structured", {})).items()
                if name in entry.get("structured", {})
            }),
        }
    return {**entry, **write_frames(store, bundle.frames(entry, fields=True), parameters["alpha"], parameters["bins"])}


def _copy_entries(bundle, store, entries):
    references = [ref for entry in entries for ref in store.references(entry)]
    for ref in references:
        if bundle.manifest["documents"].get(ref["document"]) != ref["sha256"]:
            raise ProtocolError("observation document is not declared in its source manifest")
    store.copy_from(bundle.store, {ref["document"]: ref for ref in references}.values())


def compose_sources(sources, destination, *, force=False):
    """Materialize one authenticated SQLite union without changing source identities."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with session_lock(destination / ".analysis-control"):
        return _compose_sources(sources, destination, force=force)


def _compose_sources(sources, destination, *, force):
    stage = Path(tempfile.mkdtemp(prefix=".compose-", dir=destination.parent))
    target_database = destination / DATABASE
    expected_database = sha(target_database) if target_database.is_file() else None
    tasks: dict[str, Any] = {}
    records: dict[str, Any] = {}
    pairs: dict[str, Any] = {}
    provenance: list[dict[str, Any]] = []
    descriptors: dict[str, Any] = {}
    signatures: dict[str, str] = {}
    task_sources: dict[str, set[str]] = {}
    protocols: list[dict[str, Any]] = []
    numerical_protocols: list[dict[str, Any]] = []
    relaxation_protocols: list[dict[str, Any]] = []
    topics: set[str] = set()
    record_bindings: dict[str, Any] = {}
    try:
        # Caches and derived tables share this database. Preserve them across a
        # repeated composition; their own logical dependencies decide reuse.
        if expected_database is not None:
            if any(Path(str(target_database) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
                raise ValueError("composition database has SQLite sidecars; close its owner first")
            # A sealed main file has no pending WAL. Immutable read-only access
            # avoids creating fresh sidecars merely to preserve existing caches.
            with closing(sqlite3.connect(target_database.as_uri() + "?mode=ro&immutable=1", uri=True)) as previous:
                backup_database(previous, target_database, stage / DATABASE, readonly=True, journal_mode="delete")
        selected_sources = sorted(set(parse_source(s) for s in sources), key=lambda x: (x[0], str(x[1])))
        explicit_pairs = any(k == "pair" or (p / "overlay.json").is_file() for k, p in selected_sources)
        with ObservationStore(stage / DATABASE) as store:
            for index, (selector, source) in enumerate(selected_sources):
                if source == destination:
                    raise ValueError("composition output must differ from every input dataset")
                overlay = (source / "overlay.json").is_file()
                if overlay:
                    bundle = _overlay_bundle(source, stage / "imports" / str(index))
                elif any((source / kind / "raw").is_dir() for kind in KINDS):
                    imported = stage / "imports" / str(index)
                    export_raw(source, imported, force=force, kinds=None if selector == "all" else {selector},
                               resolve_pairs=not (explicit_pairs or selector == "micro"))
                    bundle = Bundle(imported)
                else:
                    bundle = Bundle(source)
                try:
                    manifest = bundle.manifest
                    selected_tasks = {t["id"]: t for t in bundle.tasks.values() if selector == "all" or t["kind"] == selector}
                    selected_records, selected_pairs, producers = {}, {}, {}
                    legacy = bundle.store is None
                    for identifier, task in selected_tasks.items():
                        if identifier not in manifest["records"]:
                            continue
                        entry = dict(manifest["records"][identifier])
                        if (explicit_pairs or selector == "micro") and task["kind"] == "micro":
                            entry.pop("pair_id", None)
                            entry.pop("pair_diagnostics", None)
                        if legacy:
                            entry = _import_legacy_entry(bundle, entry, task["parameters"], store)
                        selected_records[identifier] = entry
                        producers[identifier] = manifest.get("record_bindings", {}).get(
                            identifier, manifest["bindings"].get(task["kind"]))
                        pair_id = entry.get("pair_id") if task["kind"] == "micro" else identifier if task["kind"] == "pair" else None
                        if pair_id is not None and pair_id not in selected_pairs:
                            pair = manifest["pairs"][pair_id]
                            selected_pairs[pair_id] = _import_legacy_entry(bundle, pair, task["parameters"], store) if legacy else dict(pair)
                    source_id = fingerprint({
                        "tasks": {k: {n: v for n, v in t.items() if n != "roles"} for k, t in selected_tasks.items()},
                        "records": selected_records, "producers": producers,
                    })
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
                        if any("numerics" in task["roles"] for task in selected_tasks.values()):
                            numerical_protocols.append(bundle.plan["analysis_protocol"])
                        if any("relaxation" in task for task in selected_tasks.values()):
                            relaxation_protocols.append(bundle.plan["analysis_protocol"])
                    topics.update(bundle.plan.get("research_topics", []))
                    for task in selected_tasks.values():
                        identifier, kind = task["id"], task["kind"]
                        if kind == "pair" and "relaxation" not in task:
                            explicit_pairs = True
                        topics.update(r for r in task["roles"] if r in ("scaling", "numerics", "matched", "population", "matched_relaxation"))
                        if "effects" in task["roles"]:
                            topics.add("recommendation")
                        scientific_task = {k: v for k, v in task.items() if k != "roles"}
                        record_entry = selected_records.get(identifier)
                        content = {k: v for k, v in record_entry.items() if k not in ("pair_id", "pair_diagnostics")} if record_entry is not None else None
                        signature = fingerprint({"record": content, "producer": producers.get(identifier)})
                        if identifier in tasks:
                            if {k: v for k, v in tasks[identifier].items() if k != "roles"} != scientific_task:
                                raise ProtocolError(f"conflicting scientific specification for task {identifier}")
                            if identifier in records and record_entry is not None and signatures[identifier] != signature:
                                raise ProtocolError(f"conflicting evidence or producers for task {identifier}")
                            tasks[identifier]["roles"] = sorted(set((*tasks[identifier]["roles"], *task["roles"])))
                        else:
                            tasks[identifier] = {**task, "roles": list(task["roles"])}
                            task_sources[identifier] = set()
                        descriptor["tasks"] = sorted(set((*descriptor["tasks"], identifier)))
                        if record_entry is None:
                            continue
                        task_sources[identifier].add(source_id)
                        if identifier in records:
                            continue
                        signatures[identifier] = signature
                        record_bindings[identifier] = producers[identifier]
                        records[identifier] = record_entry
                        pair_id = record_entry.get("pair_id") if kind == "micro" else identifier if kind == "pair" else None
                        if pair_id is not None:
                            candidate = selected_pairs[pair_id]
                            if pair_id in pairs and pairs[pair_id] != candidate:
                                raise ProtocolError("shared pair identity has conflicting content")
                            pairs[pair_id] = candidate
                        for item in manifest["provenance"]:
                            if item["id"] in (identifier, pair_id):
                                provenance.append({**item, "source_id": source_id})
                    if not legacy:
                        _copy_entries(bundle, store, [*selected_records.values(), *selected_pairs.values()])
                finally:
                    bundle.close()
            if not tasks or not records:
                raise FileNotFoundError("composition needs at least one selected completed observation")
            wanted = {ref["document"]: ref["sha256"]
                      for entry in (*records.values(), *pairs.values()) for ref in store.references(entry)}
            all_digests = store.digests
            documents = {key: all_digests[key] for key in wanted}
        if not protocols:
            protocols = [bundle.plan["analysis_protocol"]]
        # Keep a uniform scan's clock separate from the matched terminal-median clock.
        protocols.sort(key=lambda p: ("relaxation" in p, fingerprint(p)))
        protocol = dict(protocols[0])
        for other in protocols[1:]:
            if any(protocol.get(k) != other.get(k) for k in STATISTICAL_PROTOCOL):
                raise ProtocolError("source statistical analysis protocols differ")
        if relaxation_protocols:
            windows = []
            for source_protocol in relaxation_protocols:
                window = dict(source_protocol["relaxation"])
                for key in ("primary_clock", "primary_reference", "uncertainty_unit", "population_stop_policy",
                            "population_max_steps", "population_claim", "measure_stopping"):
                    # A recomposed bundle may carry only the scan's settings at the top level.
                    if key not in window:
                        window[key] = source_protocol[key]
                windows.append(window)
            if len({fingerprint(item) for item in windows}) != 1:
                raise ProtocolError("incompatible matched relaxation analysis windows")
            protocol["relaxation"] = windows[0]
        else:
            protocol.pop("relaxation", None)
        protocol["prefix_taus"] = sorted({float(t) for p in protocols for t in p.get("prefix_taus", [])})
        protocol["confidence_radii"] = sorted({t["parameters"]["epsilon"] for t in tasks.values()})
        if len({fingerprint(p.get("numerical_baseline")) for p in numerical_protocols}) > 1:
            raise ProtocolError("source numerical baselines differ; analyze numerical controls separately")
        if numerical_protocols:
            protocol["numerical_baseline"] = numerical_protocols[0]["numerical_baseline"]
        if len({p.get("main_snapshot_tau") for p in protocols}) > 1:
            protocol["main_snapshot_tau"] = None
        if len({p.get("matched_population") for p in protocols}) > 1:
            protocol["matched_population"] = None
        plan = freeze_plan(destination / "plan.json", {
            "schema": 1, "profile": "composed", "research_topics": sorted(topics),
            "analysis_protocol": protocol, "tasks": [tasks[k] for k in sorted(tasks)],
            "source_plans": sorted({p["plan_fingerprint"] for d in descriptors.values() for p in d["plans"]}),
        })
        composition = {
            "schema": 1, "sources": [descriptors[k] for k in sorted(descriptors)],
            "task_sources": {k: sorted(v) for k, v in sorted(task_sources.items())},
            "explicit_pair_sources": explicit_pairs,
            "sample_policy": "identical task/content/producer copies count once; producer cohorts remain distinct",
        }
        # Publish a sealed SQLite snapshot through the shared WAL-aware lifecycle.
        with DocumentStore(stage / DATABASE, readonly=True) as source_store:
            source_store.backup(target_database, expected_destination_sha256=expected_database, journal_mode="delete")
        atomic_json(destination / "composition.json", composition)
        atomic_json(destination / "data_manifest.json", {
            "schema": SCHEMA, "database": DATABASE, "plan_fingerprint": plan["plan_fingerprint"], "records": records,
            "pairs": pairs, "documents": documents, "provenance": provenance,
            "bindings": {k: v["bindings"] for k, v in sorted(descriptors.items())},
            "source_bindings": {k: v["bindings"] for k, v in sorted(descriptors.items())},
            "task_sources": composition["task_sources"], "explicit_pair_sources": explicit_pairs,
            "record_bindings": record_bindings, "composition_sha256": sha(destination / "composition.json"),
            "reused_records": 0,
        })
        return destination
    finally:
        shutil.rmtree(stage)
