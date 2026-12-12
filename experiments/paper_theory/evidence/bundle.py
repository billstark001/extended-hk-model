"""Portable CSV observations: raw readers are confined to export_raw().

Float cells use Python's round-trip representation. Matrix rows consisting only
of zeros are omitted and restored from explicit shapes; no threshold is applied.
Seeds remain decimal/hex strings in tasks.csv and integers in the frozen plan.
"""

import csv
import gzip
import io
import json
import os
import shutil
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np

from common.experiments.plans import freeze_plan, read_plan, unique_tasks
from common.io.json import atomic_json, fingerprint, sha
from common.io.tables import csv_dict_reader
from common.runtime.failures import ProtocolError

SCHEMA = 2
READABLE_SCHEMAS = (1, 2)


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


def _portable_entry(entry):
    """Copy path fields for a new export without changing scientific metadata."""
    series = entry["series"]
    return {
        **entry,
        "series": (
            [_csv_name(name, historical_stage=True) for name in series]
            if isinstance(series, list)
            else _csv_name(series, historical_stage=True)
        ),
        "arrays": {
            name: {**item, "file": _csv_name(item["file"], historical_stage=True)}
            for name, item in entry["arrays"].items()
        },
        **({"structured": {
            name: {**item, "file": _csv_name(item["file"], historical_stage=True)}
            for name, item in entry["structured"].items()
        }} if "structured" in entry else {}),
    }


@contextmanager
def csv_stream(path, mode):
    if str(path).endswith(".gz"):
        with gzip.GzipFile(filename=str(path), mode=mode[0] + "b", compresslevel=3, mtime=0) as binary:
            with io.TextIOWrapper(binary, encoding="utf-8", newline="") as handle:
                yield handle
    else:
        with open(path, mode, encoding="utf-8", newline="") as handle:
            yield handle


def csv_rows(path):
    with csv_stream(path, "rt") as handle:
        yield from csv_dict_reader(handle)


def write_rows(path, keys, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with csv_stream(path, "wt") as handle:
        writer = csv.writer(handle)
        writer.writerow(keys)
        writer.writerows(rows)


def number(value):
    if value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def write_matrices(directory, arrays, bins):
    """One ordinary CSV column per grid coordinate, explicit row and native shape."""
    info = {}
    for name, value in arrays.items():
        value = np.asarray(value, dtype=float)
        path = directory / (name + ".csv.gz")
        flat = value.ravel()

        def rows():
            for start in range(0, len(flat), bins):
                row = flat[start : start + bins]
                if np.any(row != 0):
                    yield [start // bins, *row.tolist(), *([""] * (bins - len(row)))]

        write_rows(path, ["row", *[f"v{i}" for i in range(bins)]], rows())
        info[name] = {"file": str(path), "shape": list(value.shape), "width": bins}
    return info


def write_structured(directory, arrays):
    """Keep snapshot ledgers as indexed JSON cells in ordinary portable CSV."""
    info = {}
    for name, value in arrays.items():
        value = np.asarray(value)
        if value.ndim != 1 or value.dtype.kind not in ("U", "S"):
            raise ProtocolError("structured snapshot must be a one-dimensional JSON string vector")
        path = directory / (name + ".csv.gz")
        write_rows(path, ["index", "json"], ([i, str(item)] for i, item in enumerate(value)))
        info[name] = {"file": str(path), "shape": list(value.shape), "encoding": "json"}
    return info


def write_frames(directory, frames, alpha, bins):
    keys = sorted({k for f in frames for k, v in f.items() if np.asarray(v).ndim == 0})
    path = directory / "series.csv.gz"
    write_rows(
        path,
        ["frame", "tau", *keys],
        ([i, f["time"] * alpha, *[f.get(k, "") for k in keys]] for i, f in enumerate(frames)),
    )
    arrays: dict[str, dict[int, Any]] = defaultdict(dict)
    for i, frame in enumerate(frames):
        for name, value in frame.items():
            value = np.asarray(value)
            if value.ndim and value.size:
                arrays[name][i] = value
    fields = {}
    for name, values in arrays.items():
        path = directory / (name + ".csv.gz")

        def rows():
            for frame, value in values.items():
                flat = value.ravel()
                for start in range(0, len(flat), bins):
                    row = flat[start : start + bins]
                    if np.any(row != 0):
                        yield [frame, start // bins, *row.tolist(), *([""] * (bins - len(row)))]

        write_rows(path, ["frame", "row", *[f"v{i}" for i in range(bins)]], rows())
        fields[name] = {"file": str(path), "width": bins, "shapes": {str(i): list(v.shape) for i, v in values.items()}}
    return {"series": str(directory / "series.csv.gz"), "arrays": fields}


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
    """Export authenticated observations, optionally as a frozen task subset.

    Selected tasks without a raw result remain in the exported plan as missing.
    Source tasks, producer bindings and raw identities are never rewritten.
    """
    from common.io.records import content_fingerprint, record_path
    from theory.runtime.records import read_micro

    source, destination = Path(source).resolve(), Path(destination).resolve()
    plan = read_plan(source / "plan.json")
    if task_ids is not None:
        if source == destination:
            raise ValueError("task subset export must use a different destination")
        plan = _subset_plan(plan, task_ids)
    destination.mkdir(parents=True, exist_ok=True)
    plan = freeze_plan(destination / "plan.json", plan)
    subset = _validate_subset_plan(plan)
    stage = Path(tempfile.mkdtemp(prefix=".csv-export-", dir=destination))
    entries, pairs, provenance = {}, {}, []
    previous = None
    if not force and (destination / "data_manifest.json").is_file():
        previous = json.loads((destination / "data_manifest.json").read_text())
        if previous.get("schema") != SCHEMA or previous.get("plan_fingerprint") != plan["plan_fingerprint"]:
            previous = None
    old_hashes = {r["id"]: r["sha256"] for r in previous["provenance"]} if previous else {}
    reused = 0

    def reuse_tree(kind, identifier):
        assert previous is not None
        prefix = f"data/{kind}/{identifier}/"
        for name, expected in previous["files"].items():
            if _csv_name(name).startswith(prefix) and sha(destination / _csv_name(name)) != expected:
                raise ProtocolError(f"cached CSV content changed: {name}")
        shutil.copytree(destination / "data" / kind / identifier, stage / kind / identifier, copy_function=os.link)

    initial_hashes = defaultdict(set)
    result: Any
    try:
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
                entry = _portable_entry(previous["records"][identifier])
                reuse_tree(kind, identifier)
                if kind == "pair":
                    pairs[identifier] = entry
                if kind == "micro":
                    initial_hashes[(p["population"], task["initial_seed"])].add(entry["initial_hash"])
                    pair_id = entry.get("pair_id") if resolve_pairs else None
                    if not resolve_pairs:
                        entry.pop("pair_id", None)
                        entry.pop("pair_diagnostics", None)
                    if pair_id is not None and pair_id not in pairs:
                        native_pair = source / "micro" / "pairs" / (pair_id + ".msgpack.lz4")
                        if pair_id in old_hashes:
                            if sha(native_pair) != old_hashes[pair_id]:
                                raise ProtocolError("shared pair content changed")
                            provenance.append(
                                {"id": pair_id, "kind": "pair", "path": str(native_pair), "sha256": old_hashes[pair_id]}
                            )
                        reuse_tree("pair", pair_id)
                        pairs[pair_id] = _portable_entry(previous["pairs"][pair_id])
                entries[identifier] = entry
                provenance.append({"id": identifier, "kind": kind, "path": str(path), "sha256": digest})
                reused += 1
                if (index + 1) % 100 == 0:
                    print(f"CSV export {index + 1}/{len(plan['tasks'])}; reused {reused}", flush=True)
                continue
            directory = stage / kind / identifier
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
                files = []
                for size, columns in series.items():
                    file = directory / f"series_{size}.csv.gz"
                    write_rows(file, list(columns), zip(*columns.values()))
                    files.append(str(file))
                entry = {
                    "kind": kind,
                    "series": files,
                    "arrays": write_matrices(directory, matrices, p["bins"]),
                    "structured": write_structured(directory, structured),
                    "diagnostics": diagnostic,
                }
            elif kind == "pair":
                from common.io.records import read_record

                record = read_record(path)
                if record["task"] != task or task.get("execution") != "pair_only":
                    raise ProtocolError("raw pair task/plan mismatch")
                result, pair = record["result"], record["result"]["pair"]
                entry = {
                    **write_frames(directory, pair["frames"], p["alpha"], p["bins"]),
                    "kind": kind,
                    "initial_hash": result["initial_hash"],
                    "diagnostics": pair["diagnostics"],
                    "frames_fingerprint": content_fingerprint(pair["frames"]),
                    "trace_metadata": {
                        name: json_value(value)
                        for name, value in pair.items() if name not in ("frames", "diagnostics")
                    },
                }
                pairs[identifier] = entry
            else:
                micro_record = read_micro(path, resolve_pair=resolve_pairs)
                if micro_record["task"] != task:
                    raise ProtocolError("raw micro task/plan mismatch")
                result = micro_record["result"]
                initial_hashes[(p["population"], task["initial_seed"])].add(result["initial_hash"])
                entry = {
                    **write_frames(directory, result["frames"], p["alpha"], p["bins"]),
                    "kind": kind,
                    "initial_hash": result["initial_hash"],
                }
                if not resolve_pairs or "pair" not in result:
                    if resolve_pairs and task.get("execution") != "micro_only":
                        raise ProtocolError("microscopic record lacks its declared paired prediction")
                    entries[identifier] = entry
                    provenance.append({"id": identifier, "kind": kind, "path": str(path), "sha256": digest})
                    continue
                pair = result["pair"]
                pair_id = result.get("pair_ref", {}).get("key") or fingerprint(
                    {
                        "parameters": p,
                        "initial_seed": task["initial_seed"],
                        "request_options": task.get("request_options", {}),
                        "initial_hash": result["initial_hash"],
                    }
                )
                pair_hash = content_fingerprint(pair["frames"])
                trace_metadata = {
                    name: json_value(value)
                    for name, value in pair.items()
                    if name not in ("frames", "diagnostics")
                }
                if pair_id not in pairs:
                    pairs[pair_id] = {
                        **write_frames(stage / "pair" / pair_id, pair["frames"], p["alpha"], p["bins"]),
                        "diagnostics": pair["diagnostics"],
                        "frames_fingerprint": pair_hash,
                        "trace_metadata": trace_metadata,
                    }
                    reference = result.get("pair_ref")
                    if reference:
                        pair_path = path.parent.parent / "pairs" / (pair_id + ".msgpack.lz4")
                        provenance.append(
                            {"id": pair_id, "kind": "pair", "path": str(pair_path), "sha256": reference["sha256"]}
                        )
                elif pairs[pair_id]["frames_fingerprint"] != pair_hash:
                    raise ProtocolError("deterministic shared pair changed between branches")
                elif pairs[pair_id].get("trace_metadata", {}) != trace_metadata:
                    raise ProtocolError("deterministic shared pair support metadata changed between branches")
                entry = {
                    **entry,
                    "pair_id": pair_id,
                    "initial_hash": result["initial_hash"],
                    "pair_diagnostics": pair["diagnostics"],
                }
            entries[identifier] = entry
            provenance.append({"id": identifier, "kind": kind, "path": str(path), "sha256": digest})
            if (index + 1) % 50 == 0:
                print(f"CSV export {index + 1}/{len(plan['tasks'])}", flush=True)
        if not entries:
            raise FileNotFoundError("analysis needs at least one declared raw result")
        if any(len(values) != 1 for values in initial_hashes.values()):
            raise ProtocolError("initial state changed under recommendation or process control")

        def relative(value):
            if isinstance(value, dict):
                return {k: relative(v) for k, v in value.items()}
            if isinstance(value, list):
                return [relative(v) for v in value]
            if isinstance(value, str):
                try:
                    descendant = Path(value).relative_to(stage)
                except ValueError:
                    pass
                else:
                    return "data/" + descendant.as_posix()
            return value

        task_rows = [
            {
                **t["parameters"],
                "id": t["id"],
                "kind": t["kind"],
                "roles": ";".join(t["roles"]),
                "initial": t.get("initial", ""),
                "branch": t.get("branch", ""),
                "initial_seed": str(t.get("initial_seed", "")),
                "process_seed": str(t.get("process_seed", "")),
                "pair_id": entries.get(t["id"], {}).get("pair_id", ""),
            }
            for t in plan["tasks"]
        ]
        task_columns = list(dict.fromkeys(k for row in task_rows for k in row))
        write_rows(stage / "tasks.csv", task_columns, ([r.get(k, "") for k in task_columns] for r in task_rows))
        write_rows(
            stage / "grids.csv",
            ["bins", "bin", "left", "right", "center"],
            (
                [bins, i, -1 + 2 * i / bins, -1 + 2 * (i + 1) / bins, -1 + 2 * (i + 0.5) / bins]
                for bins in sorted({t["parameters"]["bins"] for t in plan["tasks"]})
                for i in range(bins)
            ),
        )
        write_rows(
            stage / "provenance.csv",
            ["id", "kind", "path", "sha256"],
            ([r[k] for k in ("id", "kind", "path", "sha256")] for r in provenance),
        )
        file_hashes = {"data/" + f.relative_to(stage).as_posix(): sha(f) for f in sorted(stage.rglob("*.csv*"))}
        old = destination / ".previous-data"
        if old.exists():
            shutil.rmtree(old)
        if (destination / "data").exists():
            os.replace(destination / "data", old)
        os.replace(stage, destination / "data")
        atomic_json(
            destination / "data_manifest.json",
            {
                "schema": SCHEMA,
                "plan_fingerprint": plan["plan_fingerprint"],
                **({"task_subset": subset} if subset is not None else {}),
                "records": json_value(relative(entries)),
                "pairs": json_value(relative(pairs)),
                "files": file_hashes,
                "provenance": provenance,
                "bindings": {
                    kind: json.loads((source / kind / "binding.json").read_text())
                    for kind in ("measure", "micro", "pair")
                    if (source / kind / "binding.json").is_file()
                },
                "reused_records": reused,
                "float_encoding": "round-trip float64; zero matrix rows restored from native shape",
                "structured_encoding": "indexed snapshot JSON cells in CSV; per-step moving ledgers are not cumulative",
                "units": {
                    "time": "physical t",
                    "tau": "alpha*t",
                    "rho": "node mass per cell, or per actual support when frame positions are present",
                    "edge": "directed-edge measure mass; source is row, target is column",
                    "positions": "actual moving support; paired with frame rho/edge",
                    "projected_rho": "read-only node mass on declared physical comparison grid",
                    "projected_edge": "read-only edge mass on declared physical comparison grid",
                    "snapshot_native_positions": "actual moving support at each snapshot; never a fixed axis",
                    "snapshot_moving_ledgers": "last opportunity-step ledger at each snapshot; step 0 empty, never interval cumulative",
                },
                "grid_file": "data/grids.csv",
            },
        )
        if old.exists():
            shutil.rmtree(old)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return destination


class Bundle:
    """Read and lazily authenticate local CSV files, without consulting raw paths."""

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
        self._files: dict[str, str] = {}
        for name, expected in self.manifest["files"].items():
            portable = _csv_name(name)
            if portable in self._files:
                raise ProtocolError("duplicate CSV path aliases in analysis bundle")
            self._files[portable] = expected
        self.used = {}

    def path(self, relative):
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
            value = np.zeros(item["shape"], dtype=float)
            flat, width = value.ravel(), item["width"]
            for row in csv_rows(self.path(item["file"])):
                start = int(row["row"]) * width
                cells = [float(row[f"v{i}"]) for i in range(min(width, len(flat) - start))]
                flat[start : start + len(cells)] = cells
            result[name] = value
        return result

    def frames(self, info, fields=True):
        frames = []
        for row in csv_rows(self.path(info["series"])):
            frames.append({k: number(v) for k, v in row.items() if k not in ("frame", "tau") and v != ""})
        if fields:
            for name, item in info["arrays"].items():
                for index, shape in item["shapes"].items():
                    frames[int(index)][name] = np.zeros(shape, dtype=float)
                width = item["width"]
                for row in csv_rows(self.path(item["file"])):
                    flat = frames[int(row["frame"])][name].ravel()
                    start = int(row["row"]) * width
                    cells = [float(row[f"v{i}"]) for i in range(min(width, len(flat) - start))]
                    flat[start : start + len(cells)] = cells
        return frames

    def structured(self, info, names=None):
        result: dict[str, Any] = {}
        for name, item in info.items():
            decoded_name = name.removesuffix("_json")
            if names is not None and name not in names and decoded_name not in names:
                continue
            if item.get("encoding") != "json" or len(item["shape"]) != 1:
                raise ProtocolError("unsupported structured snapshot encoding")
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
        files = set()
        metadata = {}
        for task in tasks:
            source_id = task.get("source_task_id", task["id"])
            entry = self.manifest["records"][source_id]
            items = {source_id: entry}
            pair_id = None if task.get("unpaired") else task.get("pair_id", entry.get("pair_id"))
            if task["kind"] == "micro" and pair_id is not None:
                items[pair_id] = self.manifest["pairs"][pair_id]
            for identifier, item in items.items():
                series = item["series"]
                files.update(series if isinstance(series, list) else [series])
                if fields:
                    files.update(value["file"] for value in item["arrays"].values())
                    files.update(value["file"] for value in item.get("structured", {}).values())
                metadata[identifier] = fingerprint({k: v for k, v in item.items() if fields or k not in ("arrays", "structured")})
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
            if task["kind"] == "pair" and task["id"] in self.manifest["records"]:
                predictions[identity(task, self.manifest["records"][task["id"]])].append(task)
        result = {}
        explicit_pairs = bool(self.manifest.get("explicit_pair_sources"))
        for task in self.tasks.values():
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
            rows = list(csv_rows(self.path(file)))
            result.update({k: np.array([number(r[k]) for r in rows]) for k in rows[0]})
        names = None if fields is True else (set() if fields is False else fields)
        result.update(self.matrices(entry["arrays"], names))
        result.update(self.structured(entry.get("structured", {}), names))
        return result

    def record(self, task, *, pair_cache=None, fields=True):
        source_id = task.get("source_task_id", task["id"])
        entry = self.manifest["records"][source_id]
        pair_id = None if task.get("unpaired") else task.get("pair_id", entry.get("pair_id"))
        result = {"initial_hash": entry["initial_hash"], "frames": self.frames(entry, fields)}
        if pair_id is None:
            return {"task": task, "micro_task": self.tasks[source_id], "result": result}
        cached = pair_cache if pair_cache is not None else {}
        if pair_id not in cached:
            cached[pair_id] = self.frames(self.manifest["pairs"][pair_id], fields)
        pair_entry = self.manifest["pairs"][pair_id]
        micro_times = np.asarray([f["time"] for f in result["frames"]])
        pair_times = np.asarray([f["time"] for f in cached[pair_id]])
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
                    "frames": cached[pair_id],
                    "diagnostics": pair_entry.get("diagnostics", entry.get("pair_diagnostics", {})),
                },
                "pair_frames_fingerprint": pair_entry["frames_fingerprint"],
            },
        }
