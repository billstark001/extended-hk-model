"""Realized activity from read-only microscopic archives and portable NPZ collections.

Run arrays have shape ``(observed_len,)``: ``completed`` counts successful
tie replacements in update t->t+1; ``V`` is the mean absolute opinion change
at the source's stored precision. R is derived as completed / metadata['nodes'].
Frozen prototype caches are read without changing their producer metadata.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
from contextlib import closing
from pathlib import Path

import lz4.frame
import msgpack
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from common.io.atomic import atomic_path
from common.io.json import atomic_json, canonical, fingerprint, read_json, sha
from common.io.paths import reject_output_overlap
from common.io.references import portable_path, resolve_path
from common.io.tables import write_csv

RUN_SCHEMA = "ehk-activity-run/v1"
COLLECTION_SCHEMA = "ehk-activity-collection/v1"
LEGACY_RUN_SCHEMAS = {"ehk-activity-extended-v1", "ehk-activity-qc-censored-prefix-v1"}
LEGACY_COLLECTION_SCHEMAS = {"ehk-activity-extended-v1", "ehk-activity-validated-prefix-collection-v1"}
KEY = ["slice", "alpha", "q", "p", "policy"]
IDENTITY = ["dataset", "name", *KEY]


def _stat(path):
    info = Path(path).stat()
    return {"bytes": info.st_size, "mtime_ns": info.st_mtime_ns}


def _read_exact(stream, count):
    parts = []
    while count:
        piece = stream.read(min(count, 1 << 20))
        if not piece:
            raise ValueError("truncated accumulated opinion prefix")
        parts.append(piece)
        count -= len(piece)
    return b"".join(parts)


def source_files(run, *, horizon=None):
    """Locate a native trajectory prefix or legacy archive, initial graph and events."""
    run = Path(run).resolve()
    graph = run / "graph-0.msgpack.lz4"
    files = {"graph": graph if graph.exists() else run / "graph-0.msgpack", "events": run / "events.db"}
    if (run / "trajectory.json").exists():
        files["trajectory"] = run / "trajectory.json"
        manifest = read_json(files["trajectory"])
        for index, chunk in enumerate(manifest["chunks"]):
            if horizon is None or int(chunk["start"]) <= horizon:
                path = (run / chunk["file"]).resolve()
                if not path.is_relative_to(run):
                    raise ValueError("trajectory chunk escapes its run directory")
                files[f"chunk-{index}"] = path
        files["metadata"] = run / "metadata.json"
    else:
        accumulated = sorted(run.glob("acc-state-*.lz4"))
        if not accumulated:
            raise FileNotFoundError(f"no trajectory or accumulated state archive: {run}")
        files["opinions"] = accumulated[-1]
        if (run / "metadata.json").exists():
            files["metadata"] = run / "metadata.json"
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return files


def measure_run(run, horizon, *, identity=None, require_finished=True, epsilon=0.45):
    """Read a bounded opinion prefix and replay actual edge changes in memory.

    SQLite is immutable/read-only/query-only, a nonempty WAL is rejected, and no
    source sidecar is created. Source members and prefix hashes authenticate the
    observations; before/after file stats detect a concurrent source change.
    """
    run = Path(run).resolve()
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if require_finished and not any(run.glob("finished*")):
        raise ValueError(f"source lacks a finished marker: {run}")
    files = source_files(run, horizon=horizon)
    before = {key: _stat(path) for key, path in files.items()}
    if "trajectory" in files:
        from smp_bindings.trajectory import TrajectoryReader

        reader = TrajectoryReader(run)
        rows, nodes = reader.steps, reader.agents
        observed = min(rows - 1, horizon)
        opinions = np.asarray(reader.channel("opinions")[: observed + 1])
        precisions = sorted({reader.opinion_precision_at(step) for step in range(observed + 1)})
        header = canonical(
            {
                "format": "trajectory",
                "rows": rows,
                "nodes": nodes,
                "stored_precisions": precisions,
                "array_dtype": opinions.dtype.str,
            }
        ).encode()
        payload = opinions.tobytes()
        storage_format = "trajectory"
    else:
        with files["opinions"].open("rb") as raw, lz4.frame.open(raw, "rb") as stream:
            header = _read_exact(stream, 8)
            rows, nodes = struct.unpack("<ii", header)
            if rows < 2 or not 1 <= nodes <= np.iinfo(np.uint16).max:
                raise ValueError("invalid accumulated state dimensions")
            observed = min(rows - 1, horizon)
            payload = _read_exact(stream, (observed + 1) * nodes * 4)
            opinions = np.frombuffer(payload, dtype="<f4").reshape(observed + 1, nodes)
        storage_format, precisions = "legacy-acc-state", ["float32"]
    if rows < 2 or not 1 <= nodes <= np.iinfo(np.uint16).max or not np.isfinite(opinions).all():
        raise ValueError("invalid opinion dimensions or nonfinite stored opinion")
    if "metadata" in files:
        from smp_bindings.domain import parse_metadata

        saved = parse_metadata(read_json(files["metadata"]))
        expected = {
            "name": saved.UniqueName,
            "alpha": saved.HKParams.Influence,
            "q": saved.HKParams.RewiringRate,
            "p": saved.HKParams.RepostRate,
            "policy": saved.RecsysFactoryType,
            "history": saved.PostRetainCount,
        }
        if saved.NodeCount not in (None, nodes) or saved.HKParams.Tolerance != epsilon:
            raise ValueError("selected node count or tolerance parameter differs from source metadata")
        if any(field in (identity or {}) and identity[field] != value for field, value in expected.items()):
            raise ValueError("selected activity parameters differ from source metadata")
    differences = np.abs(np.diff(opinions.astype(np.float64), axis=0))
    activity = differences.mean(axis=1)
    alpha = (identity or {}).get("alpha")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    bound = float(alpha * epsilon + 2e-7) if alpha is not None else None
    violations = differences > bound if bound is not None else np.zeros_like(differences, dtype=bool)
    bad_updates = np.flatnonzero(violations.any(axis=1))
    outside = np.flatnonzero(((opinions < -1 - 2e-7) | (opinions > 1 + 2e-7)).any(axis=1))
    first_bad = int(bad_updates[0]) if len(bad_updates) else None
    if len(outside):
        first_range_update = max(0, int(outside[0]) - 1)
        first_bad = min(first_bad, first_range_update) if first_bad is not None else first_range_update
    opinion_qa = {
        "epsilon": epsilon,
        "step_bound": bound,
        "step_bound_tolerance": 2e-7,
        "tested_agent_updates": int(differences.size),
        "bound_violations": int(violations.sum()),
        "first_bad_update": first_bad,
        "opinion_minimum": float(opinions.min()),
        "opinion_maximum": float(opinions.max()),
        "range_violating_states": len(outside),
        "maximum_agent_displacement": float(differences.max()),
    }
    graph_bytes = files["graph"].read_bytes()
    graph_payload = lz4.frame.decompress(graph_bytes) if files["graph"].suffix == ".lz4" else graph_bytes
    graph = msgpack.unpackb(graph_payload, raw=False, strict_map_key=False)
    if graph.get("directed") is not True or set(graph["nodes"]) != set(range(nodes)):
        raise ValueError("invalid initial graph direction or nodes")
    adjacency = [set() for _ in range(nodes)]
    for node, neighbors in graph["adjacency"].items():
        if not 0 <= node < nodes or any(not 0 <= j < nodes for j in neighbors):
            raise ValueError("invalid initial graph node ID")
        adjacency[node] = set(neighbors)
    initial_degrees = list(map(len, adjacency))
    completed = np.zeros(observed, dtype=np.uint16)
    attempted = 0
    event_digest = hashlib.sha256()
    wal = Path(str(files["events"]) + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("nonempty event WAL requires a consistent source snapshot")
    uri = files["events"].resolve().as_uri() + "?mode=ro&immutable=1"
    seen, previous_step = set(), None
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute("PRAGMA query_only=ON")
        query = """SELECT e.step,e.id,e.agent_id,r.unfollow,r.follow
                   FROM events e LEFT JOIN rewiring_events r ON e.id=r.event_id
                   WHERE e.type='Rewiring' AND e.step<=? ORDER BY e.step,e.id"""
        for step, event, agent, unfollow, follow in connection.execute(query, (observed,)):
            if step < 1 or unfollow is None or follow is None:
                raise ValueError("invalid event time or missing rewiring body")
            if any(not 0 <= node < nodes for node in (agent, unfollow, follow)):
                raise ValueError("invalid event node ID")
            if step != previous_step:
                seen.clear()
                previous_step = step
            if agent in seen:
                raise ValueError("multiple rewiring events per agent and update")
            seen.add(agent)
            event_digest.update(struct.pack("<5q", step, event, agent, unfollow, follow))
            attempted += 1
            neighbors = adjacency[agent]
            if follow in neighbors:
                continue
            if unfollow not in neighbors:
                raise ValueError("rewiring event removes an absent edge")
            neighbors.remove(unfollow)
            neighbors.add(follow)
            completed[step - 1] += 1
    if list(map(len, adjacency)) != initial_degrees:
        raise ValueError("individual out-degree changed during replay")
    if any(_stat(path) != before[key] for key, path in files.items()):
        raise ValueError("source changed during activity measurement")
    metadata = {
        **(identity or {}),
        "schema": RUN_SCHEMA,
        "nodes": nodes,
        "T": rows - 1,
        "horizon": horizon,
        "observed_len": observed,
        "source_members": {path.name: before[key] for key, path in files.items()},
        "opinion_prefix_sha256": hashlib.sha256(header + payload).hexdigest(),
        "queried_rewiring_prefix_sha256": event_digest.hexdigest(),
        "initial_graph_sha256": hashlib.sha256(graph_bytes).hexdigest(),
        "events": attempted,
        "completed": int(completed.sum()),
        "blocked_events": attempted - int(completed.sum()),
        "source_unchanged": True,
        "opinion_qa": opinion_qa,
        "opinion_storage_format": storage_format,
        "stored_opinion_precisions": precisions,
    }
    if "metadata" in files:
        metadata["source_metadata_sha256"] = sha(files["metadata"])
    if "trajectory" in files:
        metadata["trajectory_manifest_sha256"] = sha(files["trajectory"])
    metadata["observations_id"] = fingerprint(
        {
            key: metadata[key]
            for key in (
                "nodes",
                "T",
                "horizon",
                "observed_len",
                "opinion_prefix_sha256",
                "queried_rewiring_prefix_sha256",
                "initial_graph_sha256",
            )
        }
    )
    return completed, activity, metadata


def write_run(path, completed, activity, metadata):
    """Atomically write compressed arrays and strict JSON metadata without pickle."""
    completed, activity = np.asarray(completed), np.asarray(activity, dtype=np.float64)
    if (
        completed.ndim != 1
        or not np.issubdtype(completed.dtype, np.number)
        or not np.isfinite(completed).all()
        or (completed < 0).any()
        or (completed > np.iinfo(np.uint16).max).any()
        or (completed != np.floor(completed)).any()
    ):
        raise ValueError("completed replacement counts must be nonnegative uint16 integers")
    completed = completed.astype(np.uint16)
    _validate_arrays(completed, activity, metadata)
    with atomic_path(path) as temporary:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, completed=completed, V=activity, metadata_json=np.asarray(canonical(metadata)))


def load_run(path):
    """Return validated count/V arrays and metadata from formal or frozen caches."""
    with np.load(path, allow_pickle=False) as archive:
        completed, activity = archive["completed"].copy(), archive["V"].copy()
        metadata = json.loads(str(archive["metadata_json"]))
    _validate_arrays(completed, activity, metadata)
    return completed, activity, metadata


def _validate_arrays(completed, activity, metadata):
    if metadata.get("schema") not in LEGACY_RUN_SCHEMAS | {RUN_SCHEMA}:
        raise ValueError("unsupported activity cache schema")
    nodes, observed = metadata.get("nodes"), metadata.get("observed_len")
    if type(nodes) is not int or not 1 <= nodes <= np.iinfo(np.uint16).max or type(observed) is not int or observed < 1:
        raise ValueError("invalid activity metadata dimensions")
    if completed.dtype != np.uint16 or activity.dtype != np.float64:
        raise ValueError("unexpected activity cache dtypes")
    if completed.ndim != 1 or completed.shape != activity.shape or len(activity) != observed:
        raise ValueError("invalid activity cache dimensions")
    if (completed > nodes).any() or not np.isfinite(activity).all() or (activity < 0).any():
        raise ValueError("invalid activity values")
    if (
        type(metadata.get("T")) is not int
        or type(metadata.get("horizon")) is not int
        or metadata["T"] < observed
        or metadata["horizon"] < observed
    ):
        raise ValueError("activity extends beyond original record or requested horizon")


def censor_run(completed, activity, metadata, cutoff):
    """Retain [0,t) of both arrays with explicit parent observation provenance."""
    stop = cutoff["from_update_t"]
    if type(stop) is not int or not 0 < stop < len(completed):
        raise ValueError("cutoff must shorten an observed activity prefix")
    reason, evidence = cutoff.get("reason"), cutoff.get("evidence_sha256")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("activity cutoff requires a concrete reason")
    if not isinstance(evidence, str) or len(evidence) != 64 or any(c not in "0123456789abcdef" for c in evidence):
        raise ValueError("activity cutoff requires the SHA256 of its evidence")
    meta = {key: metadata[key] for key in (*IDENTITY, "nodes", "T", "horizon", "history")}
    meta.update(
        schema=RUN_SCHEMA,
        observed_len=stop,
        parent_observed_len=len(completed),
        parent_metadata_sha256=fingerprint(metadata),
        qc_censor_from=stop,
        qc_reason=reason,
        qc_evidence_sha256=evidence,
        retained_activity_sha256=hashlib.sha256(completed[:stop].tobytes() + activity[:stop].tobytes()).hexdigest(),
    )
    for field in (
        "opinion_qa",
        "observations_id",
        "source_members",
        "opinion_prefix_sha256",
        "queried_rewiring_prefix_sha256",
        "initial_graph_sha256",
        "source_metadata_sha256",
        "trajectory_manifest_sha256",
        "opinion_storage_format",
        "stored_opinion_precisions",
    ):
        if field in metadata:
            meta["parent_" + field] = metadata[field]
    return completed[:stop].copy(), activity[:stop].copy(), meta


def _receipt(collection):
    path = Path(collection) / "collection_complete.json"
    receipt = read_json(path)
    if receipt.get("schema") not in LEGACY_COLLECTION_SCHEMAS | {COLLECTION_SCHEMA}:
        raise ValueError("unsupported activity collection schema")
    if receipt.get("failures") or receipt.get("successful") != receipt.get("selected"):
        raise ValueError("activity collection is incomplete")
    return receipt


def read_manifest(collection, *, verify=True):
    """Resolve owner-relative/catalog/legacy paths and authenticate cache members.

    Returned cache_path values are resolved execution locations in memory; frozen
    input documents are never changed. EHK_PATH_MAP explicitly relocates legacy
    absolute paths, including when the original location still exists.
    """
    collection = Path(collection).resolve()
    receipt = _receipt(collection)
    manifest_path = collection / "manifest.csv"
    expected = receipt.get("output_sha256", {}).get("manifest.csv") or receipt.get("manifest_sha256")
    if receipt["schema"] == COLLECTION_SCHEMA and (
        not isinstance(expected, str)
        or len(expected) != 64
        or not isinstance(receipt.get("selection_sha256"), str)
        or len(receipt["selection_sha256"]) != 64
    ):
        raise ValueError("formal activity collections require manifest and selection SHA256")
    if expected is not None and sha(manifest_path) != expected:
        raise ValueError("activity manifest differs from completion receipt")
    rows = pd.read_csv(manifest_path)
    required = {*IDENTITY, "observed_len", "horizon", "T", "cache_path", "cache_sha256"}
    if not required.issubset(rows.columns) or rows.duplicated(["dataset", "name"]).any():
        raise ValueError("missing activity manifest fields or duplicated run identities")
    if len(rows) != receipt["selected"] or not len(rows):
        raise ValueError("activity manifest membership differs from completed collection")
    selection_path = collection / "selection.csv"
    if receipt["schema"] == COLLECTION_SCHEMA and not selection_path.is_file():
        raise ValueError("formal activity collection is missing its selection")
    if selection_path.exists():
        if receipt.get("selection_sha256") and sha(selection_path) != receipt["selection_sha256"]:
            raise ValueError("activity selection differs from completion receipt")
        selection = pd.read_csv(selection_path)
        if set(map(tuple, selection[IDENTITY].itertuples(index=False, name=None))) != set(
            map(tuple, rows[IDENTITY].itertuples(index=False, name=None))
        ):
            raise ValueError("activity manifest and selection disagree")
    paths = []
    for row in rows.to_dict("records"):
        path = resolve_path(row["cache_path"], base=collection, expected_sha256=row["cache_sha256"] if verify else None)
        if verify:
            _, _, meta = load_run(path)
            for field in IDENTITY + ["observed_len", "horizon", "T"]:
                if meta.get(field) != row[field]:
                    raise ValueError(f"activity cache/manifest mismatch for {field}: {path}")
        paths.append(str(path))
    rows["cache_path"] = paths
    return rows


def aggregate_collection(collection, output, *, include_rescaled=False):
    """Export equal-run per-step means, t intervals and observed support.

    Zeros are retained and unavailable tails are absent. The common-prefix field
    ends when the first original cohort member ends, independently of survivors.
    Optional historical R/q and V/alpha columns are derived, never extra data.
    """
    collection, output = Path(collection).resolve(), Path(output).resolve()
    rows = read_manifest(collection)
    reject_output_overlap(
        output,
        [
            collection / "manifest.csv",
            collection / "selection.csv",
            collection / "collection_complete.json",
            *rows.cache_path,
        ],
    )
    output.mkdir(parents=True, exist_ok=True)
    metric_names = ["R", "V"] + (["h_inferred", "m_inferred"] if include_rescaled else [])
    output_rows, coverage = [], []
    for key, members in rows.groupby(KEY, sort=True):
        head = dict(zip(KEY, key))
        length = int(members.observed_len.max())
        dense = np.full((len(members), length, 2), np.nan)
        for i, row in enumerate(members.to_dict("records")):
            counts, activity, meta = load_run(row["cache_path"])
            dense[i, : len(counts), 0] = counts / meta["nodes"]
            dense[i, : len(counts), 1] = activity
        n = np.isfinite(dense[:, :, 0]).sum(axis=0)
        means = np.nansum(dense, axis=0) / n[:, None]
        sd = np.sqrt(
            np.divide(
                np.nansum((dense - means[None, :, :]) ** 2, axis=0),
                n[:, None] - 1,
                out=np.full_like(means, np.nan),
                where=n[:, None] > 1,
            )
        )
        critical = np.full(length, np.nan)
        valid = n > 1
        critical[valid] = student_t.ppf(0.975, n[valid] - 1) / np.sqrt(n[valid])
        coverage.append(
            {
                **head,
                "selected": len(members),
                "horizon": int(members.horizon.max()),
                "common_prefix": int(members.observed_len.min()),
                "last_step_support": int(n[-1]),
                "full_horizon_cohort": int((members.observed_len == members.horizon).sum()),
                "short_records": int((members.observed_len < members.horizon).sum()),
            }
        )
        for step in range(length):
            for j, metric in enumerate(metric_names):
                scale = (1.0, 1.0, 1.0 / head["q"], 1.0 / head["alpha"])[j]
                mean, deviation = means[step, j % 2] * scale, sd[step, j % 2] * scale
                margin = critical[step] * deviation
                output_rows.append(
                    {
                        **head,
                        "step": step,
                        "metric": metric,
                        "selected": len(members),
                        "n": int(n[step]),
                        "mean": float(mean),
                        "sd": float(deviation) if np.isfinite(deviation) else None,
                        "low": float(mean - margin) if np.isfinite(margin) else None,
                        "high": float(mean + margin) if np.isfinite(margin) else None,
                    }
                )
    write_csv(output / "cell_time.csv", output_rows)
    write_csv(output / "coverage.csv", coverage)
    atomic_json(
        output / "aggregation_receipt.json",
        {
            "schema": "ehk-activity-aggregation/v1",
            "path_base": "manifest-directory",
            "collection": portable_path(collection, base=output),
            "collection_receipt_sha256": sha(collection / "collection_complete.json"),
            "manifest_sha256": sha(collection / "manifest.csv"),
            "selected": len(rows),
            "metrics": metric_names,
            "zero_values_retained": True,
            "tail_padding": False,
            "outputs": {name: sha(output / name) for name in ("cell_time.csv", "coverage.csv")},
        },
    )
    return output / "cell_time.csv"
