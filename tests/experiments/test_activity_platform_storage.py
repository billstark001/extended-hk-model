"""Activity archive semantics and portable, authenticated observation collections."""

import os
import shutil
import sqlite3
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import lz4.frame
import msgpack
import numpy as np
import pandas as pd
import pytest

from common.io.json import atomic_json, sha
from common.io.tables import write_csv
from ehk.analysis.activity import (
    COLLECTION_SCHEMA,
    RUN_SCHEMA,
    aggregate_collection,
    load_run,
    measure_run,
    read_manifest,
    write_run,
)
from ehk.micro.scenarios import create_scenario_metadata
from experiments.paper.main_scan.activity_platform.__main__ import main
from experiments.paper.main_scan.activity_platform.adopt import adopt
from experiments.paper.main_scan.activity_platform.collect import collect


@pytest.fixture(autouse=True)
def local_locations(monkeypatch):
    monkeypatch.delenv("EHK_CATALOG", raising=False)
    monkeypatch.delenv("EHK_PATH_MAP", raising=False)


def identity(name="sample"):
    return {
        "dataset": "batch",
        "name": name,
        "slice": "diagonal",
        "alpha": 0.005,
        "q": 0.005,
        "p": 0.1,
        "policy": "StructureM9",
        "history": 0,
    }


def raw_run(root, *, invalid=False):
    root.mkdir(parents=True)
    states = np.asarray([np.asarray([-0.1, 0.1, -0.2, 0.2]) + 0.0001 * i for i in range(5)], dtype="<f4")
    if invalid:
        states[3, 0] += 0.1
    with lz4.frame.open(root / "acc-state-2025-01-01T000000Z.lz4", "wb") as stream:
        stream.write(struct.pack("<ii", 5, 4) + states.tobytes())
    graph = {"directed": True, "nodes": list(range(4)), "adjacency": {0: [1, 2], 1: [2], 2: [3], 3: []}}
    (root / "graph-0.msgpack").write_bytes(msgpack.packb(graph))
    with sqlite3.connect(root / "events.db") as connection:
        connection.execute("CREATE TABLE events (step INTEGER,id INTEGER,agent_id INTEGER,type TEXT)")
        connection.execute("CREATE TABLE rewiring_events (event_id INTEGER,unfollow INTEGER,follow INTEGER)")
        connection.executemany("INSERT INTO events VALUES (?,?,?,'Rewiring')", [(1, 1, 0), (1, 2, 1), (2, 3, 0)])
        connection.executemany("INSERT INTO rewiring_events VALUES (?,?,?)", [(1, 1, 3), (2, 2, 2), (3, 2, 1)])
    (root / "finished-test").touch()
    return root, states


def collection(root, *, legacy=False, count=2):
    root.mkdir(parents=True)
    records = []
    for index in range(count):
        head = identity(f"sample-{index}")
        observed = 4 - index
        meta = {
            **head,
            "schema": "ehk-activity-extended-v1" if legacy else RUN_SCHEMA,
            "nodes": 4,
            "T": 4,
            "horizon": 4,
            "observed_len": observed,
        }
        cache = root / "cache" / f"sample-{index}.npz"
        write_run(cache, np.asarray([1, 1, 0, 0][:observed]), np.asarray([0.001, 0.001, 0, 0][:observed]), meta)
        records.append(
            {
                **head,
                "observed_len": observed,
                "T": 4,
                "horizon": 4,
                "cache_path": str(cache.resolve()) if legacy else cache.relative_to(root).as_posix(),
                "cache_sha256": sha(cache),
            }
        )
    write_csv(root / "manifest.csv", records)
    write_csv(root / "selection.csv", [{k: v for k, v in row.items() if k in identity()} for row in records])
    atomic_json(
        root / "collection_complete.json",
        {
            "schema": "ehk-activity-extended-v1" if legacy else COLLECTION_SCHEMA,
            "selected": count,
            "successful": count,
            "failures": [],
            "manifest_sha256": sha(root / "manifest.csv"),
            "selection_sha256": sha(root / "selection.csv"),
        },
    )
    return root


def test_native_activity_replays_successful_replacements_and_float64_difference(tmp_path):
    run, states = raw_run(tmp_path / "raw")
    before = {path.name: (sha(path), path.stat().st_mtime_ns) for path in run.iterdir()}
    counts, activity, meta = measure_run(run, 10, identity=identity())
    assert counts.tolist() == [1, 1, 0, 0]
    np.testing.assert_array_equal(activity, np.abs(np.diff(states.astype(float), axis=0)).mean(axis=1))
    assert meta["nodes"] == 4 and meta["T"] == meta["observed_len"] == 4
    assert meta["events"] == 3 and meta["blocked_events"] == 1
    assert meta["opinion_qa"]["first_bad_update"] is None
    assert before == {path.name: (sha(path), path.stat().st_mtime_ns) for path in run.iterdir()}
    (run / "events.db-wal").write_bytes(b"not a consistent snapshot")
    with pytest.raises(ValueError, match="WAL"):
        measure_run(run, 10, identity=identity())


@pytest.mark.parametrize("counts", [[-1], [0.5], [65536], [5], [float("nan")]])
def test_write_run_rejects_invalid_counts_before_publishing(tmp_path, counts):
    destination = tmp_path / "bad.npz"
    meta = {**identity(), "schema": RUN_SCHEMA, "nodes": 4, "T": 1, "horizon": 1, "observed_len": 1}
    with pytest.raises(ValueError):
        write_run(destination, counts, [0.0], meta)
    assert not destination.exists()


def test_formal_collection_copies_relocates_and_authenticates_from_other_cwd(tmp_path, monkeypatch):
    source = collection(tmp_path / "source")
    adopted = adopt(source, tmp_path / "portable")
    moved = tmp_path / "elsewhere" / "portable"
    moved.parent.mkdir()
    shutil.copytree(adopted, moved)
    monkeypatch.chdir(tmp_path.parent)
    rows = read_manifest(moved)
    assert len(rows) == 2
    assert all(Path(path).is_relative_to(moved) for path in rows.cache_path)
    assert all(not Path(value).is_absolute() for value in pd.read_csv(moved / "manifest.csv").cache_path)
    Path(rows.cache_path.iloc[0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        read_manifest(moved)


def test_legacy_cache_adoption_preserves_bytes_and_metadata_and_explicit_remapping(tmp_path, monkeypatch):
    source = collection(tmp_path / "legacy", legacy=True)
    source_copy = tmp_path / "relocated-legacy"
    shutil.copytree(source, source_copy)
    mapping = tmp_path / "path-map.json"
    atomic_json(mapping, {"schema": 1, "roots": [{"from": str(source.resolve()), "to": "relocated-legacy"}]})
    monkeypatch.setenv("EHK_PATH_MAP", str(mapping))
    rows = read_manifest(source_copy)
    assert all(Path(path).is_relative_to(source_copy) for path in rows.cache_path)
    target = adopt(source_copy, tmp_path / "adopted")
    result = read_manifest(target)
    assert result.cache_sha256.tolist() == rows.cache_sha256.tolist()
    assert load_run(result.cache_path.iloc[0])[2]["schema"] == "ehk-activity-extended-v1"


def test_censor_keeps_both_prefixes_original_horizon_and_terminal_time(tmp_path):
    source = collection(tmp_path / "original")
    censors = [
        {
            "dataset": "batch",
            "name": "sample-0",
            "from_update_t": 2,
            "reason": "verified invalid named-agent update",
            "evidence_sha256": "a" * 64,
        }
    ]
    target = adopt(source, tmp_path / "censored", censors=censors)
    rows = read_manifest(target)
    bad = rows[rows.name == "sample-0"].iloc[0]
    original = read_manifest(source).iloc[0]
    b, v, meta = load_run(bad.cache_path)
    ob, ov, _ = load_run(original.cache_path)
    np.testing.assert_array_equal(b, ob[:2])
    np.testing.assert_array_equal(v, ov[:2])
    assert meta["T"] == meta["horizon"] == 4 and meta["observed_len"] == 2
    assert meta["parent_cache_sha256"] == original.cache_sha256
    assert rows[rows.name == "sample-1"].cache_sha256.iloc[0] == read_manifest(source).iloc[1].cache_sha256


def test_aggregation_uses_metadata_n_retains_zeros_and_reports_support_loss(tmp_path):
    source = collection(tmp_path / "observations")
    path = aggregate_collection(source, source / "tables")
    table = pd.read_csv(path)
    r = table[table.metric == "R"]
    assert r["mean"].tolist() == [0.25, 0.25, 0.0, 0.0]
    assert r.n.tolist() == [2, 2, 2, 1]
    assert set(table.metric) == {"R", "V"}
    assert pd.read_csv(path.parent / "coverage.csv").common_prefix.iloc[0] == 3
    with pytest.raises(ValueError, match="overlaps"):
        aggregate_collection(source, source)


def test_collect_concurrency_reaches_pool_and_preserves_resume_identity(tmp_path):
    run, _ = raw_run(tmp_path / "raw")
    selection, output = tmp_path / "selection.csv", tmp_path / "collection"
    write_csv(selection, [{**identity(), "run_path": str(run), "horizon": 4}])
    args = ["collect", "--selection", str(selection), "--output", str(output)]
    with patch(f"{collect.__module__}.ThreadPoolExecutor", wraps=ThreadPoolExecutor) as pool:
        main(args)
        pool.assert_called_once_with(max_workers=8)
        before = read_manifest(output).iloc[0]
        pool.reset_mock()
        main([*args, "--concurrency", "12"])
        pool.assert_called_once_with(max_workers=12)
    assert sha(before.cache_path) == before.cache_sha256


@pytest.mark.parametrize("flag,value", [("--workers", "8"), ("--concurrency", "0"), ("--concurrency", "1.5")])
def test_collect_rejects_retired_and_invalid_flags_before_reading_selection(tmp_path, flag, value):
    output = tmp_path / "collection"
    with pytest.raises(SystemExit) as error:
        main(["collect", "--selection", str(tmp_path / "missing.csv"), "--output", str(output), flag, value])
    assert error.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, "2"])
def test_collect_rejects_invalid_concurrency_before_writing(tmp_path, value):
    output = tmp_path / "collection"
    with pytest.raises(ValueError, match="concurrency must be a positive integer"):
        collect([], output, concurrency=value)
    assert not output.exists()


def test_collect_rejects_invalid_update_then_accepts_evidenced_prefix(tmp_path):
    run, _ = raw_run(tmp_path / "raw", invalid=True)
    rows = pd.DataFrame([{**identity(), "run_path": str(run), "horizon": 4}])
    with pytest.raises(ValueError, match="invalid HK opinion update at t=2"):
        collect(rows, tmp_path / "rejected")
    assert not (tmp_path / "rejected" / "collection_complete.json").exists()
    cutoff = {
        "dataset": "batch",
        "name": "sample",
        "from_update_t": 2,
        "reason": "external validation of non-HK reassignment",
        "evidence_sha256": "b" * 64,
    }
    target = collect(rows, tmp_path / "accepted", censors=[cutoff])
    member = read_manifest(target).iloc[0]
    b, v, meta = load_run(member.cache_path)
    assert len(b) == len(v) == 2 and meta["T"] == meta["horizon"] == 4
    # Safe resume rechecks the selected raw observations; it retains identical NPZ bytes.
    before = sha(member.cache_path)
    collect(rows, target, censors=[cutoff])
    assert sha(member.cache_path) == before


def test_resume_detects_changed_event_content_with_preserved_file_metadata(tmp_path):
    run, _ = raw_run(tmp_path / "raw")
    rows = pd.DataFrame([{**identity(), "run_path": str(run), "horizon": 4}])
    target = collect(rows, tmp_path / "observations")
    before = read_manifest(target).iloc[0]
    event_path = run / "events.db"
    info = event_path.stat()
    with sqlite3.connect(event_path) as connection:
        connection.execute("UPDATE rewiring_events SET follow=1 WHERE event_id=1")
    os.utime(event_path, ns=(info.st_atime_ns, info.st_mtime_ns))
    assert event_path.stat().st_size == info.st_size
    with pytest.raises(ValueError, match="cached prefix or source changed"):
        collect(rows, target)
    assert sha(before.cache_path) == before.cache_sha256


def native_run(root):
    from smp_bindings.domain import to_wire

    run, states = raw_run(root)
    for path in run.glob("acc-state-*.lz4"):
        path.unlink()
    # Retain increments smaller than float32 resolution to check actual float64 storage.
    states = states.astype("<f8") + np.arange(5)[:, None] * 2e-10
    chunks = []
    for index, (start, stop) in enumerate(((0, 3), (3, 5))):
        block = states[start:stop].astype("<f8").tobytes()
        payload = lz4.frame.compress(block)
        encoded = b"SMPTRJ03" + struct.pack("<IIBB", stop - start, 4, 8, 8)
        encoded += struct.pack("<BI", 0, len(payload)) + payload
        encoded += struct.pack("<BI", 2, 0) * 2
        path = run / f"trajectory-{index:04}.smpc"
        path.write_bytes(encoded)
        chunks.append({"start": start, "end": stop - 1, "file": path.name, "sha256": sha(path)})
    atomic_json(
        run / "trajectory.json",
        {
            "version": 3,
            "agents": 4,
            "next_step": 5,
            "precision": {"opinions": "float64", "opinion_sums": "float64"},
            "chunks": chunks,
        },
    )
    graph = run / "graph-0.msgpack"
    (run / "graph-0.msgpack.lz4").write_bytes(lz4.frame.compress(graph.read_bytes()))
    graph.unlink()
    metadata = replace(
        create_scenario_metadata(
            "sample", influence=0.005, rewiring=0.005, repost_rate=0.1, recsys_type="StructureM9", post_retain_count=0
        ),
        NodeCount=4,
        DataVersion=2,
    )
    atomic_json(run / "metadata.json", to_wire(metadata))
    return run, states


def test_native_chunked_float64_trajectory_and_compressed_graph(tmp_path):
    run, states = native_run(tmp_path / "native")
    before = {path.name: sha(path) for path in run.iterdir()}
    counts, activity, metadata = measure_run(run, 4, identity=identity())
    assert counts.tolist() == [1, 1, 0, 0]
    np.testing.assert_array_equal(activity, np.abs(np.diff(states, axis=0)).mean(axis=1))
    assert not np.array_equal(activity, np.abs(np.diff(states.astype("<f4").astype(float), axis=0)).mean(axis=1))
    assert metadata["opinion_storage_format"] == "trajectory"
    assert metadata["stored_opinion_precisions"] == ["float64"]
    assert before == {path.name: sha(path) for path in run.iterdir()}
    (run / "trajectory-0001.smpc").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        measure_run(run, 4, identity=identity())


def test_native_metadata_must_agree_with_selected_parameters(tmp_path):
    run, _ = native_run(tmp_path / "native")
    with pytest.raises(ValueError, match="parameter"):
        measure_run(run, 4, identity={**identity(), "alpha": 0.01})


def test_identical_raw_content_with_touched_mtime_can_resume(tmp_path):
    run, _ = raw_run(tmp_path / "raw")
    rows = pd.DataFrame([{**identity(), "run_path": str(run), "horizon": 4}])
    output = collect(rows, tmp_path / "observations")
    before = read_manifest(output).iloc[0]
    for path in run.iterdir():
        info = path.stat()
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1000000000))
    collect(rows, output)
    assert sha(before.cache_path) == before.cache_sha256


@pytest.mark.parametrize("missing", ["manifest_sha256", "selection_sha256"])
def test_formal_collections_require_member_and_selection_hashes(tmp_path, missing):
    source = collection(tmp_path / "formal")
    path = source / "collection_complete.json"
    body = __import__("json").loads(path.read_text())
    body.pop(missing)
    atomic_json(path, body)
    with pytest.raises(ValueError, match="require manifest and selection SHA256"):
        read_manifest(source)
