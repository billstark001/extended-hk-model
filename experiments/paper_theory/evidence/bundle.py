"""Authenticated SQLite observations and read-only historical CSV bundles."""

import json
from collections import defaultdict
from collections.abc import Collection
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np

from common.experiments.plans import freeze_plan, read_plan, unique_tasks
from common.io.json import atomic_json, fingerprint, sha
from common.io.tables import csv_rows, parse_csv_scalar
from common.runtime.failures import ProtocolError

SCHEMA = 3
READABLE_SCHEMAS = (1, 2, 3)


def _field_names(fields):
    """Normalize the public all/scalar/named-array selection contract."""
    if fields is True:
        return None
    if fields is False:
        return frozenset()
    if (not isinstance(fields, Collection) or isinstance(fields, (str, bytes))
            or any(not isinstance(name, str) for name in fields)):
        raise TypeError("fields must be a bool or a collection of array field names")
    return frozenset(fields)


def _selected_entry(entry, fields):
    names = _field_names(fields)
    if names is None:
        return entry
    selected = {key: value for key, value in entry.items() if key not in ("arrays", "structured")}
    for key in ("arrays", "structured"):
        members = {name: value for name, value in entry.get(key, {}).items()
                   if name in names or key == "structured" and name.removesuffix("_json") in names}
        if members:
            selected[key] = members
    return selected


def json_value(value):
    """Preserve nested scientific trace metadata in portable JSON primitives."""
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _csv_name(value, *, historical_stage=False):
    """Resolve a declared CSV name independently of the producer's OS.

    Earlier Windows exports recorded native separators and, in record entries,
    the temporary export directory. Only that known staging form is relocated;
    callers still require a matching local file and its declared content hash.
    """
    if not isinstance(value, str):
        raise ProtocolError("CSV file name must be a string")
    text = value.replace("\\", "/")
    parts = text.split("/")
    if PurePosixPath(text).is_absolute() or PureWindowsPath(text).drive:
        stages = [index for index, part in enumerate(parts) if part.startswith(".csv-export-")]
        if not historical_stage or len(stages) != 1:
            raise ProtocolError("CSV file escapes analysis bundle")
        parts = ["data", *parts[stages[0] + 1 :]]
    if len(parts) < 2 or parts[0] != "data" or any(part in ("", ".", "..") for part in parts):
        raise ProtocolError("CSV file escapes analysis bundle")
    return PurePosixPath(*parts).as_posix()


def _subset_plan(plan, task_ids):
    """Describe a portable view while retaining the complete authenticated source."""
    identifiers = list(task_ids)
    if not identifiers or any(not isinstance(identifier, str) or not identifier for identifier in identifiers):
        raise ValueError("task_ids must contain nonempty task identifiers")
    wanted = set(identifiers)
    if len(wanted) != len(identifiers):
        raise ValueError("task_ids contains duplicate identifiers")
    unknown = wanted - {task["id"] for task in plan["tasks"]}
    if unknown:
        raise ValueError(f"task_ids outside the frozen plan: {', '.join(sorted(unknown))}")
    selected = [task for task in plan["tasks"] if task["id"] in wanted]
    return {
        **{name: value for name, value in plan.items() if name != "plan_fingerprint"},
        "tasks": selected,
        "task_subset": {"source_plan": plan, "task_ids": [task["id"] for task in selected]},
    }


def _validate_subset_plan(plan):
    """Authenticate a view's source and exact intended coverage without raw access."""
    subset = plan.get("task_subset")
    if subset is None:
        return None
    try:
        source = subset["source_plan"]
        content = {name: value for name, value in source.items() if name != "plan_fingerprint"}
        if fingerprint(content) != source["plan_fingerprint"]:
            raise ProtocolError("task subset source plan content/hash mismatch")
        unique_tasks(source["tasks"])
        _validate_subset_plan(source)
        candidate = _subset_plan(source, subset["task_ids"])
        if fingerprint(candidate) != plan["plan_fingerprint"]:
            raise ProtocolError("task subset differs from its declared source tasks")
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, ProtocolError):
            raise
        raise ProtocolError("invalid task subset source plan") from error
    return {"source_plan_fingerprint": source["plan_fingerprint"], "task_ids": subset["task_ids"]}


def export_raw(source, destination, *, force=False, kinds=None, resolve_pairs=True, task_ids=None):
    """Export authenticated observations to one lossless SQLite experiment store."""
    from common.io.records import content_fingerprint, read_record, record_path
    from theory.runtime.records import read_micro
    from theory.runtime.relaxation import validate_relaxation

    from .storage import DATABASE, ObservationStore, write_frames, write_matrices, write_series, write_structured

    source, destination = Path(source).resolve(), Path(destination).resolve()
    plan = read_plan(source / "plan.json")
    if task_ids is not None:
        if source == destination:
            raise ValueError("task subset export must use a different destination")
        plan = _subset_plan(plan, task_ids)
    destination.mkdir(parents=True, exist_ok=True)
    plan = freeze_plan(destination / "plan.json", plan)
    subset = _validate_subset_plan(plan)
    previous = None
    manifest_path = destination / "data_manifest.json"
    if manifest_path.is_file():
        saved = json.loads(manifest_path.read_text())
        if saved.get("schema") != SCHEMA:
            raise ProtocolError("export storage format differs; use a new output directory")
        if saved.get("plan_fingerprint") != plan["plan_fingerprint"]:
            raise ProtocolError("export plan differs; use a new output directory")
        if not force:
            previous = saved
    old_hashes = {r["id"]: r["sha256"] for r in previous["provenance"]} if previous else {}
    entries, pairs, provenance = {}, {}, []
    initial_hashes = defaultdict(set)
    reused = 0
    result: Any
    with ObservationStore(destination / DATABASE) as store:
        for index, task in enumerate(plan["tasks"]):
            identifier, kind, p = task["id"], task["kind"], task["parameters"]
            if kinds is not None and kind not in kinds:
                continue
            raw = source / kind / "raw"
            path = raw / (identifier + ".npz") if kind == "measure" else record_path(raw, identifier)
            if not path.is_file():
                continue
            digest = sha(path)
            if previous and identifier in previous["records"] and old_hashes.get(identifier) == digest:
                entry = dict(previous["records"][identifier])
                for reference in store.references(entry):
                    store.body(reference)
                if kind == "pair":
                    pairs[identifier] = entry
                if kind == "micro":
                    initial_hashes[(p["population"], task["initial_seed"])].add(entry["initial_hash"])
                    pair_id = entry.get("pair_id") if resolve_pairs else None
                    if not resolve_pairs:
                        entry.pop("pair_id", None)
                        entry.pop("pair_diagnostics", None)
                    if pair_id is not None and pair_id not in pairs:
                        pair_entry = previous["pairs"][pair_id]
                        for reference in store.references(pair_entry):
                            store.body(reference)
                        native_pair = source / "micro" / "pairs" / (pair_id + ".msgpack.lz4")
                        if pair_id in old_hashes:
                            if sha(native_pair) != old_hashes[pair_id]:
                                raise ProtocolError("shared pair content changed")
                            provenance.append({"id": pair_id, "kind": "pair", "path": str(native_pair), "sha256": old_hashes[pair_id]})
                        pairs[pair_id] = pair_entry
                entries[identifier] = entry
                provenance.append({"id": identifier, "kind": kind, "path": str(path), "sha256": digest})
                reused += 1
                continue
            if kind == "measure":
                with np.load(path, allow_pickle=False) as archive:
                    if json.loads(str(archive["metadata"])) != task:
                        raise ProtocolError("raw measure task/plan mismatch")
                    arrays = {k: archive[k] for k in archive.files if k not in ("metadata", "diagnostics")}
                    diagnostic = json.loads(str(archive["diagnostics"]))
                series: dict[int, dict[str, Any]] = defaultdict(dict)
                matrices, structured = {}, {}
                for name, value in arrays.items():
                    if name.endswith("_json") and value.dtype.kind in ("U", "S"):
                        structured[name] = value
                    elif name.startswith(("snapshot_", "final_")) or value.ndim != 1:
                        matrices[name] = value
                    else:
                        series[len(value)][name] = value
                entry = {"kind": kind, "series": [write_series(store, columns) for columns in series.values()],
                         "arrays": write_matrices(store, matrices, p["bins"]),
                         "structured": write_structured(store, structured), "diagnostics": diagnostic}
            elif kind == "pair":
                record = read_record(path)
                if record["task"] != task or task.get("execution") != "pair_only":
                    raise ProtocolError("raw pair task/plan mismatch")
                result, pair = record["result"], record["result"]["pair"]
                if "relaxation" in task:
                    validate_relaxation(task, result)
                entry = {**write_frames(store, pair["frames"], p["alpha"], p["bins"]),
                         "kind": kind, "initial_hash": result["initial_hash"], "diagnostics": pair["diagnostics"],
                         "frames_fingerprint": content_fingerprint(pair["frames"]),
                         "trace_metadata": {name: json_value(value) for name, value in pair.items() if name not in ("frames", "diagnostics")}}
                pairs[identifier] = entry
            else:
                micro_record = read_micro(path, resolve_pair=resolve_pairs)
                if micro_record["task"] != task:
                    raise ProtocolError("raw micro task/plan mismatch")
                result = micro_record["result"]
                if task.get("micro_stopping"):
                    from theory.runtime.completed import micro_endpoint

                    micro_endpoint(task, result)
                initial_hashes[(p["population"], task["initial_seed"])].add(result["initial_hash"])
                entry = {**write_frames(store, result["frames"], p["alpha"], p["bins"]),
                         "kind": kind, "initial_hash": result["initial_hash"]}
                if "relaxation" in task:
                    validate_relaxation(task, result)
                    entry["relaxation"] = write_series(store, result["relaxation"])
                for name in ("stopping", "checkpoint"):
                    if name in result:
                        entry[name] = json_value(result[name])
                if resolve_pairs and "pair" in result:
                    pair = result["pair"]
                    pair_id = result.get("pair_ref", {}).get("key") or fingerprint({
                        "parameters": p, "initial_seed": task["initial_seed"],
                        "request_options": task.get("request_options", {}), "initial_hash": result["initial_hash"]})
                    pair_hash = content_fingerprint(pair["frames"])
                    trace_metadata = {name: json_value(value) for name, value in pair.items() if name not in ("frames", "diagnostics")}
                    if pair_id not in pairs:
                        pairs[pair_id] = {**write_frames(store, pair["frames"], p["alpha"], p["bins"]),
                                          "diagnostics": pair["diagnostics"], "frames_fingerprint": pair_hash,
                                          "trace_metadata": trace_metadata}
                        if result.get("pair_ref"):
                            pair_path = path.parent.parent / "pairs" / (pair_id + ".msgpack.lz4")
                            provenance.append({"id": pair_id, "kind": "pair", "path": str(pair_path),
                                               "sha256": result["pair_ref"]["sha256"]})
                    elif pairs[pair_id]["frames_fingerprint"] != pair_hash:
                        raise ProtocolError("deterministic shared pair changed between branches")
                    elif pairs[pair_id].get("trace_metadata", {}) != trace_metadata:
                        raise ProtocolError("deterministic shared pair support metadata changed between branches")
                    entry.update(pair_id=pair_id, pair_diagnostics=pair["diagnostics"])
                elif resolve_pairs and task.get("execution") != "micro_only":
                    raise ProtocolError("microscopic record lacks its declared paired prediction")
            entries[identifier] = entry
            provenance.append({"id": identifier, "kind": kind, "path": str(path), "sha256": digest})
            if (index + 1) % 50 == 0:
                print(f"SQLite export {index + 1}/{len(plan['tasks'])}", flush=True)
        if not entries:
            raise FileNotFoundError("analysis needs at least one declared raw result")
        if any(len(values) != 1 for values in initial_hashes.values()):
            raise ProtocolError("initial state changed under recommendation or process control")
        documents = {reference["document"]: reference["sha256"]
                     for entry in [*entries.values(), *pairs.values()] for reference in store.references(entry)}
        manifest = {"schema": SCHEMA, "database": DATABASE, "plan_fingerprint": plan["plan_fingerprint"],
                    **({"task_subset": subset} if subset is not None else {}),
                    "records": json_value(entries), "pairs": json_value(pairs),
                    "documents": documents, "provenance": provenance,
                    "bindings": {kind: json.loads((source / kind / "binding.json").read_text())
                                 for kind in ("measure", "micro", "pair") if (source / kind / "binding.json").is_file()},
                    "reused_records": reused,
                    "float_encoding": "typed NumPy arrays; lossless npy+zlib document codec",
                    "structured_encoding": "typed JSON snapshot vectors; per-step moving ledgers are not cumulative",
                    "units": {"time": "physical t", "tau": "alpha*t",
                              "rho": "node mass per cell, or per actual support when frame positions are present",
                              "edge": "directed-edge measure mass; source is row, target is column",
                              "positions": "actual moving support; paired with frame rho/edge",
                              "projected_rho": "read-only node mass on declared physical comparison grid",
                              "projected_edge": "read-only edge mass on declared physical comparison grid",
                              "snapshot_native_positions": "actual moving support at each snapshot; never a fixed axis",
                              "snapshot_moving_ledgers": "last opportunity-step ledger at each snapshot; step 0 empty, never interval cumulative"}}
    atomic_json(manifest_path, manifest)
    return destination


class Bundle:
    """Read local observations lazily, without consulting provenance raw paths."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.plan = read_plan(self.root / "plan.json")
        subset = _validate_subset_plan(self.plan)
        self.manifest = json.loads((self.root / "data_manifest.json").read_text())
        if self.manifest["schema"] not in READABLE_SCHEMAS or self.manifest["plan_fingerprint"] != self.plan["plan_fingerprint"]:
            raise ProtocolError("CSV bundle schema/plan mismatch")
        if subset is not None and self.manifest.get("task_subset") != subset:
            raise ProtocolError("CSV bundle task subset/source mismatch")
        if "composition_sha256" in self.manifest and sha(self.root / "composition.json") != self.manifest["composition_sha256"]:
            raise ProtocolError("composition source manifest content changed")
        self.tasks = {t["id"]: t for t in self.plan["tasks"]}
        self.store = self.documents = None
        self._files: dict[str, str] = {}
        self.used = {}
        if self.manifest["schema"] == SCHEMA:
            from .storage import DATABASE, ObservationStore, document_references

            if self.manifest.get("database") != DATABASE:
                raise ProtocolError("unsupported observation database location")
            declared = self.manifest.get("documents", {})
            references = {ref["document"]: ref["sha256"] for entry in
                          [*self.manifest["records"].values(), *self.manifest["pairs"].values()]
                          for ref in document_references(entry)}
            if declared != references:
                raise ProtocolError("observation document index differs from declared records")
            if set(self.manifest["records"]) - self.tasks.keys():
                raise ProtocolError("observation record IDs are outside the frozen plan")
            self.store = ObservationStore(self.root / DATABASE, readonly=True)
            self.documents = self.store.documents
            return
        for name, expected in self.manifest["files"].items():
            portable = _csv_name(name)
            if portable in self._files:
                raise ProtocolError("duplicate CSV path aliases in analysis bundle")
            self._files[portable] = expected

    def close(self):
        if self.store is not None:
            self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if self.store is not None:
            return self.store.__exit__(kind, value, traceback)

    def read_document(self, reference):
        from .storage import DATABASE, OBS_NAMESPACE, reference_key

        if self.store is None:
            raise ProtocolError("historical CSV bundle has no observation documents")
        key = reference_key(reference)
        if self.manifest["documents"].get(key) != reference["sha256"]:
            raise ProtocolError("observation document is not declared in the bundle")
        value = self.store.get(reference)
        self.used[f"{DATABASE}#{OBS_NAMESPACE}/{key}"] = reference["sha256"]
        return value

    def document_refs(self, entry, *, fields=True):
        from .storage import document_references

        return document_references(_selected_entry(entry, fields))

    def path(self, relative):
        if self.store is not None:
            raise ProtocolError("SQLite observation resources are document references, not file paths")
        portable = _csv_name(relative, historical_stage=True)
        if portable not in self._files:
            raise ProtocolError(f"CSV file is not declared in analysis bundle: {relative}")
        path = self.root / portable
        if not path.resolve().is_relative_to(self.root):
            raise ProtocolError("CSV file escapes analysis bundle")
        if relative not in self.used:
            actual = sha(path)
            if actual != self._files[portable]:
                raise ProtocolError(f"CSV content changed: {relative}")
            self.used[relative] = actual
        return path

    def matrices(self, info, names=None):
        result = {}
        for name, item in info.items():
            if names is not None and name not in names:
                continue
            if self.store is not None:
                value = self.read_document(item)
                if not isinstance(value, np.ndarray) or list(value.shape) != item["shape"]:
                    raise ProtocolError("stored observation array shape differs from its declaration")
                result[name] = value
                continue
            value = np.zeros(item["shape"], dtype=float)
            flat, width = value.ravel(), item["width"]
            for row in csv_rows(self.path(item["file"])):
                start = int(row["row"]) * width
                cells = [float(row[f"v{i}"]) for i in range(min(width, len(flat) - start))]
                flat[start : start + len(cells)] = cells
            result[name] = value
        return result

    def frames(self, info, fields=True):
        names = _field_names(fields)
        if self.store is not None:
            document = self.read_document(info["series"])
            if document.get("format") != "frames-v1" or not isinstance(document.get("length"), int):
                raise ProtocolError("unsupported scalar frame document")
            frames: list[dict[str, Any]] = [{} for _ in range(document["length"])]
            for name, column in document["columns"].items():
                values = column["values"]
                indices = column.get("indices", range(len(frames)))
                if len(values) != len(indices) or len(set(map(int, indices))) != len(indices):
                    raise ProtocolError("stored scalar frame indices differ from values")
                for index, value in zip(indices, values):
                    if not 0 <= int(index) < len(frames):
                        raise ProtocolError("stored scalar frame index is outside the declared range")
                    frames[int(index)][name] = value.item() if isinstance(value, np.generic) else value
            if names is None or names:
                for name, item in info["arrays"].items():
                    if names is not None and name not in names:
                        continue
                    arrays = self.read_document(item)
                    if set(arrays) != set(item["shapes"]):
                        raise ProtocolError("stored frame array indices differ from declared snapshots")
                    for index, shape in item["shapes"].items():
                        value = arrays[index]
                        if not 0 <= int(index) < len(frames) or not isinstance(value, np.ndarray) or list(value.shape) != shape:
                            raise ProtocolError("stored frame array shape or index differs")
                        frames[int(index)][name] = value
            return frames
        frames = []
        for row in csv_rows(self.path(info["series"])):
            frames.append({k: parse_csv_scalar(v) for k, v in row.items() if k not in ("frame", "tau") and v != ""})
        if names is None or names:
            for name, item in info["arrays"].items():
                if names is not None and name not in names:
                    continue
                indices = [int(index) for index in item["shapes"]]
                if len(indices) != len(set(indices)) or any(not 0 <= index < len(frames) for index in indices):
                    raise ProtocolError("stored frame array index differs from declared snapshots")
                for index, shape in item["shapes"].items():
                    frames[int(index)][name] = np.zeros(shape, dtype=float)
                width = item["width"]
                if width < 1:
                    raise ProtocolError("stored frame array row width must be positive")
                covered: dict[int, set[int]] = {index: set() for index in indices}
                for row in csv_rows(self.path(item["file"])):
                    index = int(row["frame"])
                    if index not in covered:
                        raise ProtocolError("stored frame array index differs from declared snapshots")
                    flat = frames[index][name].ravel()
                    start = int(row["row"]) * width
                    if not 0 <= start < len(flat) or start in covered[index]:
                        raise ProtocolError("stored frame array rows differ from declared shape")
                    cells = [float(row[f"v{i}"]) for i in range(min(width, len(flat) - start))]
                    flat[start : start + len(cells)] = cells
                    covered[index].add(start)
                if any(sum(min(width, frames[index][name].size - start) for start in offsets)
                       != frames[index][name].size for index, offsets in covered.items()):
                    raise ProtocolError("stored frame array rows differ from declared shape")
        return frames

    def structured(self, info, names=None):
        result: dict[str, Any] = {}
        for name, item in info.items():
            decoded_name = name.removesuffix("_json")
            if names is not None and name not in names and decoded_name not in names:
                continue
            if item.get("encoding") != "json" or len(item["shape"]) != 1:
                raise ProtocolError("unsupported structured snapshot encoding")
            if self.store is not None:
                array = self.read_document(item)
                if not isinstance(array, np.ndarray) or list(array.shape) != item["shape"]:
                    raise ProtocolError("stored structured snapshot shape differs")
                ordered = [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in array]
                result[name] = array
                result[decoded_name] = [json.loads(value) for value in ordered]
                continue
            values: dict[int, str] = {}
            size = item["shape"][0]
            for row in csv_rows(self.path(item["file"])):
                index = int(row["index"])
                if not 0 <= index < size or index in values:
                    raise ProtocolError("invalid or duplicate structured snapshot index")
                values[index] = row["json"]
            if len(values) != size:
                raise ProtocolError("missing structured snapshot")
            ordered = [values[i] for i in range(size)]
            result[name] = np.asarray(ordered, dtype=str)
            result[decoded_name] = [json.loads(value) for value in ordered]
        return result

    def dependencies(self, tasks, *, fields=True):
        files: set[str] = set()
        metadata = {}
        for task in tasks:
            source_id = task.get("source_task_id", task["id"])
            entry = self.manifest["records"][source_id]
            items = {source_id: entry}
            pair_id = None if task.get("unpaired") else task.get("pair_id", entry.get("pair_id"))
            if task["kind"] == "micro" and pair_id is not None:
                items[pair_id] = self.manifest["pairs"][pair_id]
            for identifier, item in items.items():
                selected = _selected_entry(item, fields)
                if self.store is not None:
                    files.update(ref["document"] for ref in self.document_refs(selected))
                    metadata[identifier] = fingerprint(selected)
                    continue
                series = item["series"]
                files.update(series if isinstance(series, list) else [series])
                files.update(value["file"] for value in selected.get("arrays", {}).values())
                files.update(value["file"] for value in selected.get("structured", {}).values())
                metadata[identifier] = fingerprint(selected)
        if self.store is not None:
            references = {key: self.manifest["documents"][key] for key in sorted(files)}
            for key, digest in references.items():
                self.store.body({"document": key, "sha256": digest})
            return {"documents": references, "metadata": metadata}
        return {
            "files": {
                name: self._files[_csv_name(name, historical_stage=True)] for name in sorted(files) if self.path(name)
            },
            "metadata": metadata,
        }

    def analysis_tasks(self):
        """Create explicit comparison views without rewriting source micro tasks.

        Standalone predictions may join a microscopic path only when the complete
        initial-state hash, physical settings and observation contract agree.
        Method/closure/quadrature choices belong to the prediction, while each
        microscopic source retains its own task and producer in the bundle.
        """
        from dataclasses import asdict

        from theory.parameters import Parameters

        def identity(task, entry):
            parameters = asdict(Parameters(**task["parameters"]))
            for name in tuple(parameters):
                if name in ("bins", "quadrature", "opinion_method") or name.startswith("moving_"):
                    parameters.pop(name)
            return fingerprint({
                "initial_hash": entry["initial_hash"], "parameters": parameters,
                "request_options": {name: value for name, value in task.get("request_options", {}).items()
                                    if name != "max_request_working_set_bytes"},
                "selection": task.get("selection"),
            })

        predictions = defaultdict(list)
        for task in self.tasks.values():
            # Split budgets use different stop times and dedicated short-window joins.
            if "relaxation" in task:
                continue
            if task["kind"] == "pair" and task["id"] in self.manifest["records"]:
                predictions[identity(task, self.manifest["records"][task["id"]])].append(task)
        result = {}
        explicit_pairs = bool(self.manifest.get("explicit_pair_sources"))
        for task in self.tasks.values():
            if "relaxation" in task:
                continue
            if task["kind"] != "micro" or task["id"] not in self.manifest["records"]:
                result[task["id"]] = {**task}
                if task["kind"] == "pair" and task["id"] in self.manifest.get("record_bindings", {}):
                    producer = fingerprint(self.manifest["record_bindings"][task["id"]])
                    result[task["id"]].update(pair_producer=producer, analysis_cohort=producer)
                continue
            entry = self.manifest["records"][task["id"]]
            matches = predictions.get(identity(task, entry), [])
            if "pair_id" in entry and not explicit_pairs:
                result[task["id"]] = {**task}
            for prediction in matches:
                link = {"micro_task_id": task["id"], "pair_task_id": prediction["id"]}
                identifier = "comparison_" + fingerprint(link)[:24]
                result[identifier] = {
                    **task, "id": identifier, "source_task_id": task["id"], "pair_id": prediction["id"],
                    "parameters": prediction["parameters"], "comparison": link,
                    "micro_bins": task["parameters"]["bins"], "pair_bins": prediction["parameters"]["bins"],
                    "comparison_grid_compatible": task["parameters"]["bins"] == prediction["parameters"]["bins"],
                }
            if ("pair_id" not in entry and not matches) or (explicit_pairs and not matches):
                result[task["id"]] = {**task, "unpaired": True}
        if self.manifest.get("task_sources"):
            initial_groups = defaultdict(set)
            for task in result.values():
                if task["kind"] != "micro":
                    continue
                source_id = task.get("source_task_id", task["id"])
                if source_id not in self.manifest["records"]:
                    continue
                micro_producer = self.manifest["record_bindings"][source_id]
                producer = {"micro": micro_producer}
                if "comparison" in task:
                    producer["pair"] = self.manifest["record_bindings"][task["pair_id"]]
                task["analysis_cohort"] = fingerprint(producer)
                task["micro_producer"] = fingerprint(micro_producer)
                task["pair_producer"] = fingerprint(producer["pair"]) if "pair" in producer else ""
                task["source_initial"] = task["initial"]
                initial_groups[(task["parameters"]["population"], task["micro_producer"])].add(
                    (self.manifest["records"][source_id]["initial_hash"], task["source_initial"])
                )
            for task in result.values():
                if "micro_producer" in task:
                    group = initial_groups[(task["parameters"]["population"], task["micro_producer"])]
                    hashes = list(dict.fromkeys(h for h, _ in sorted(group, key=lambda x: (x[1], x[0]))))
                    source_id = task.get("source_task_id", task["id"])
                    task["initial"] = hashes.index(self.manifest["records"][source_id]["initial_hash"])
            # The same stochastic path may have been stored under legacy and
            # independent-execution task IDs. Its prediction views are reusable,
            # but copying/relabeling it never creates an independent process.
            seen: dict[str, str] = {}
            unique: dict[str, Any] = {}
            process_views: dict[str, list[str]] = defaultdict(list)
            process_scalars: dict[str, str] = {}
            for task in result.values():
                if "micro_producer" not in task:
                    unique[task["id"]] = task
                    continue
                source_id = task.get("source_task_id", task["id"])
                entry = self.manifest["records"][source_id]
                physical = asdict(Parameters(**self.tasks[source_id]["parameters"]))
                for name in tuple(physical):
                    if name in ("bins", "quadrature", "opinion_method") or name.startswith("moving_"):
                        physical.pop(name)
                process = fingerprint({
                    "producer": task["micro_producer"], "initial_hash": entry["initial_hash"],
                    "physical": physical, "selection": task.get("selection"), "process_seed": task["process_seed"],
                })
                prediction = task.get("pair_id", entry.get("pair_id")) if self.has_pair(task) else None
                view_identity = fingerprint({"process": process, "prediction": prediction})
                scalar = fingerprint([
                    {k: v for k, v in f.items() if k in ("time", "step") or k.startswith("exact_")}
                    for f in self.frames(entry, fields=False)
                ])
                if process in process_scalars and scalar != process_scalars[process]:
                    raise ProtocolError("same microscopic process identity has conflicting observations")
                process_scalars[process] = scalar
                if prediction is None and process_views[process]:
                    continue
                if prediction is not None:
                    for previous in process_views[process]:
                        if previous in unique and not self.has_pair(unique[previous]):
                            unique.pop(previous)
                if view_identity in seen:
                    previous = seen[view_identity]
                    unique[previous]["roles"] = sorted(set((*unique[previous]["roles"], *task["roles"])))
                    continue
                seen[view_identity] = task["id"]
                process_views[process].append(task["id"])
                unique[task["id"]] = task
            result = unique
        return result

    def has_pair(self, task):
        if task.get("unpaired"):
            return False
        entry = self.manifest["records"].get(task.get("source_task_id", task["id"]), {})
        return task.get("pair_id", entry.get("pair_id")) is not None

    def prediction(self, task, *, fields=True):
        """Read a standalone deterministic prediction with its own task identity."""
        entry = self.manifest["records"][task["id"]]
        if task["kind"] != "pair":
            raise ValueError("prediction requires a standalone pair task")
        return {"task": task, "result": {
            "initial_hash": entry["initial_hash"],
            "pair": {**entry.get("trace_metadata", {}), "frames": self.frames(entry, fields),
                     "diagnostics": entry["diagnostics"]},
        }}

    def case(self, task, fields=True):
        entry, p = self.manifest["records"][task["id"]], task["parameters"]
        result = {
            **p,
            "r": p["ratio"],
            "source": task["id"] + ".npz",
            "diagnostics": entry["diagnostics"],
            "converged": entry["diagnostics"]["converged"],
        }
        for file in entry["series"]:
            if self.store is not None:
                columns = self.read_document(file)
                if not isinstance(columns, dict) or any(not isinstance(value, np.ndarray) for value in columns.values()):
                    raise ProtocolError("stored measure series must contain typed array columns")
                result.update(columns)
                continue
            rows = list(csv_rows(self.path(file)))
            result.update({k: np.array([parse_csv_scalar(r[k]) for r in rows]) for k in rows[0]})
        names = _field_names(fields)
        result.update(self.matrices(entry["arrays"], names))
        result.update(self.structured(entry.get("structured", {}), names))
        return result

    def record(self, task, *, pair_cache=None, fields=True):
        source_id = task.get("source_task_id", task["id"])
        entry = self.manifest["records"][source_id]
        pair_id = None if task.get("unpaired") else task.get("pair_id", entry.get("pair_id"))
        result = {"initial_hash": entry["initial_hash"], "frames": self.frames(entry, fields)}
        result.update({name: entry[name] for name in ("stopping", "checkpoint") if name in entry})
        if "relaxation" in entry:
            result["relaxation"] = self.read_document(entry["relaxation"])
        if pair_id is None:
            return {"task": task, "micro_task": self.tasks[source_id], "result": result}
        cached = pair_cache if pair_cache is not None else {}
        cache_key = pair_id, _field_names(fields)
        if cache_key not in cached:
            cached[cache_key] = self.frames(self.manifest["pairs"][pair_id], fields)
        pair_entry = self.manifest["pairs"][pair_id]
        micro_times = np.asarray([f["time"] for f in result["frames"]])
        pair_times = np.asarray([f["time"] for f in cached[cache_key]])
        if task.get("comparison") and (
            not len(micro_times) or not len(pair_times)
            or not np.array_equal(micro_times[[0, -1]], pair_times[[0, -1]])
            or np.any(np.diff(micro_times) <= 0) or np.any(np.diff(pair_times) <= 0)
        ):
            raise ProtocolError("comparison micro and pair observation windows differ")
        return {
            "task": task,
            "micro_task": self.tasks[source_id],
            "comparison": task.get("comparison"),
            "result": {
                **result,
                "pair": {
                    **pair_entry.get("trace_metadata", {}),
                    "frames": cached[cache_key],
                    "diagnostics": pair_entry.get("diagnostics", entry.get("pair_diagnostics", {})),
                },
                "pair_frames_fingerprint": pair_entry["frames_fingerprint"],
            },
        }
