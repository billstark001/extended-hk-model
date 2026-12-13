"""Lossless, authenticated observations use one database without CSV staging."""

import json
import math
from copy import deepcopy

import numpy as np
import pytest

from common.experiments.plans import freeze_plan
from common.io.json import sha
from common.io.tables import write_rows
from common.runtime.failures import ProtocolError
from experiments.paper_theory.evidence.bundle import Bundle, export_raw
from experiments.paper_theory.evidence.design import design
from experiments.paper_theory.evidence.storage import (
    DATABASE,
    OBS_NAMESPACE,
    ObservationStore,
    write_frames,
)
from tests.experiments.test_theory_named_tasks import synthetic_records


def test_document_codec_preserves_bits_dtypes_shapes_and_large_integer_identities(tmp_path):
    floats = np.array([0.0, -0.0, np.inf, -np.inf, np.nan], dtype="<f8")
    integers = np.array([0, 2**63 + 19, 2**64 - 1], dtype=np.uint64)
    value = {"float": floats, "integer": integers, "large_seed": 2**64 - 1,
             "structured": np.array(['{"ledger":[]}', '{"状态":"完成"}'])}
    path = tmp_path / DATABASE
    with ObservationStore(path) as store:
        ref = store.put(value)
        restored = store.get(ref)
        assert restored["large_seed"] == 2**64 - 1
        for key in ("float", "integer", "structured"):
            assert restored[key].dtype == value[key].dtype
            assert restored[key].shape == value[key].shape
            assert restored[key].tobytes() == value[key].tobytes()
        assert store.put(restored) == ref
        assert len(store.digests) == 1


def test_observation_copy_authenticates_encoded_body_without_array_decoding(tmp_path, monkeypatch):
    with ObservationStore(tmp_path / "source.sqlite") as source:
        ref = source.put(np.arange(200).reshape(10, 20))
        expected = source.body(ref)
        monkeypatch.setattr(source, "get", lambda ref: pytest.fail("opaque copy decoded an array"))
        with ObservationStore(tmp_path / "copied.sqlite") as copied:
            copied.copy_from(source, [ref, ref])
            assert copied.body(ref) == expected
            np.testing.assert_array_equal(copied.get(ref), np.arange(200).reshape(10, 20))
        with source.connection:
            source.connection.execute("UPDATE documents SET body=? WHERE namespace=? AND key=?",
                                      ('"changed"', OBS_NAMESPACE, ref["document"]))
        with pytest.raises(ProtocolError, match="content changed"):
            source.body(ref)


def test_raw_export_preserves_native_arrays_in_one_database_and_reuses_records(tmp_path):
    raw, output = tmp_path / "raw", tmp_path / "export"
    candidate = design("smoke_scaling")
    plan = freeze_plan(raw / "plan.json", {**candidate, "tasks": candidate["tasks"][:2]})
    synthetic_records(raw, plan)
    source_hashes = {p.relative_to(raw): sha(p) for p in raw.rglob("*") if p.is_file()}
    export_raw(raw, output)
    with Bundle(output) as bundle:
        assert bundle.manifest["schema"] == 3
        assert bundle.manifest["database"] == DATABASE
        assert "files" not in bundle.manifest
        assert not list(output.rglob("*.csv*"))
        before = deepcopy(bundle.manifest["documents"])
        for task in plan["tasks"]:
            case = bundle.case(task)
            with np.load(raw / "measure/raw" / (task["id"] + ".npz"), allow_pickle=False) as archive:
                for name in archive.files:
                    if name not in ("metadata", "diagnostics"):
                        assert case[name].dtype == archive[name].dtype
                        assert case[name].tobytes() == archive[name].tobytes()
    export_raw(raw, output)
    with Bundle(output) as bundle:
        assert bundle.manifest["reused_records"] == 2
        assert bundle.manifest["documents"] == before
        dependencies = bundle.dependencies(plan["tasks"], fields=False)
        assert "documents" in dependencies and "files" not in dependencies
    assert {p.relative_to(raw): sha(p) for p in raw.rglob("*") if p.is_file()} == source_hashes
    names = {p.name for p in output.iterdir()}
    assert {"plan.json", "data_manifest.json", DATABASE} <= names
    assert names <= {"plan.json", "data_manifest.json", DATABASE, DATABASE + "-wal", DATABASE + "-shm"}
    # Read-only SQLite may retain its fixed-size coordination files; there is
    # still one database, and every committed payload is sealed into its main.
    wal = output / (DATABASE + "-wal")
    assert not wal.exists() or wal.stat().st_size == 0


def test_scalar_frame_reads_do_not_load_snapshot_array_documents(tmp_path, monkeypatch):
    root = tmp_path / "export"
    candidate = design("smoke_matched")
    task = next(t for t in candidate["tasks"] if t["kind"] == "micro")
    plan = freeze_plan(root / "plan.json", {**candidate, "tasks": [task]})
    frames = [{"time": 0.0, "step": 0, "exact_node_energy": 1.0, "rho": np.array([.4, .6])},
              {"time": 1.0, "step": 1, "exact_node_energy": -0.0, "microscopic_opinions": np.array([-.2, .5])}]
    with ObservationStore(root / DATABASE) as store:
        entry = {**write_frames(store, frames), "kind": "micro", "initial_hash": "fixture"}
        refs = {ref["document"]: ref["sha256"] for ref in store.references(entry)}
    (root / "data_manifest.json").write_text(json.dumps({
        "schema": 3, "database": DATABASE, "plan_fingerprint": plan["plan_fingerprint"],
        "records": {task["id"]: entry}, "pairs": {}, "documents": refs,
        "provenance": [], "bindings": {},
    }))
    with Bundle(root) as bundle:
        original = bundle.read_document
        array_keys = {ref["document"] for ref in entry["arrays"].values()}

        def scalar_only(ref):
            assert ref["document"] not in array_keys
            return original(ref)

        monkeypatch.setattr(bundle, "read_document", scalar_only)
        scalar = bundle.frames(entry, fields=False)
        assert scalar == [{k: v for k, v in frame.items() if np.asarray(v).ndim == 0} for frame in frames]
        monkeypatch.setattr(bundle, "read_document", original)
        full = bundle.frames(entry)
        for got, expected in zip(full, frames):
            for key, value in expected.items():
                np.testing.assert_array_equal(got[key], value)


@pytest.mark.parametrize("values", [
    [1, 2**64-1],
    [np.int64(-1), np.uint64(2**64-1)],
    [True, 1],
    [1, 1.5],
    [float('nan'), -0.0],
    [True, float('nan')],
    ['text\0', 'plain'],
])
def test_frame_scalar_columns_preserve_large_integers_and_mixed_semantic_types(tmp_path, values):
    root = tmp_path / "export"
    candidate = design("smoke_matched")
    task = next(t for t in candidate["tasks"] if t["kind"] == "micro")
    plan = freeze_plan(root / "plan.json", {**candidate, "tasks": [task]})
    frames = [{"time": float(index), "step": index, "scalar": value} for index, value in enumerate(values)]
    with ObservationStore(root / DATABASE) as store:
        entry = {**write_frames(store, frames), "kind": "micro", "initial_hash": "fixture"}
        refs = {ref["document"]: ref["sha256"] for ref in store.references(entry)}
    (root / "data_manifest.json").write_text(json.dumps({
        "schema": 3, "database": DATABASE, "plan_fingerprint": plan["plan_fingerprint"],
        "records": {task["id"]: entry}, "pairs": {}, "documents": refs,
        "provenance": [], "bindings": {},
    }))
    with Bundle(root) as bundle:
        restored = bundle.frames(entry, fields=False)
    for frame, expected in zip(restored, values):
        if isinstance(expected, np.generic):
            expected = expected.item()
        actual = frame['scalar']
        assert type(actual) is type(expected)
        if isinstance(expected, float) and math.isnan(expected):
            assert math.isnan(actual)
        elif isinstance(expected, float):
            assert np.float64(actual).tobytes() == np.float64(expected).tobytes()
        else:
            assert actual == expected


def test_malformed_document_index_cannot_reference_undeclared_payloads(tmp_path):
    raw, output = tmp_path / "raw", tmp_path / "export"
    candidate = design("smoke_scaling")
    plan = freeze_plan(raw / "plan.json", {**candidate, "tasks": candidate["tasks"][:1]})
    synthetic_records(raw, plan)
    export_raw(raw, output)
    manifest = json.loads((output / "data_manifest.json").read_text())
    manifest["documents"].pop(next(iter(manifest["documents"])))
    (output / "data_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ProtocolError, match="document index differs"):
        Bundle(output)


def test_legacy_csv_observations_remain_readable_without_sqlite_creation(tmp_path):
    root = tmp_path / "historical"
    candidate = design("smoke_scaling")
    task = candidate["tasks"][0]
    plan = freeze_plan(root / "plan.json", {**candidate, "tasks": [task]})
    series = root / "data/series.csv.gz"
    rho = root / "data/rho.csv.gz"
    values = np.linspace(0, 1, task["parameters"]["bins"])
    write_rows(series, ["time", "node_energy", "edge_energy"], [(0.0, 1.0, 2.0), (1.0, .5, .75)])
    write_rows(rho, ["row", *[f"v{i}" for i in range(len(values))]], [[0, *values]])
    entry = {"kind": "measure", "series": ["data/series.csv.gz"],
             "arrays": {"final_rho": {"file": "data/rho.csv.gz", "shape": [len(values)], "width": len(values)}},
             "diagnostics": {"converged": False}}
    (root / "data_manifest.json").write_text(json.dumps({
        "schema": 2, "plan_fingerprint": plan["plan_fingerprint"], "records": {task["id"]: entry},
        "pairs": {}, "files": {"data/series.csv.gz": sha(series), "data/rho.csv.gz": sha(rho)},
    }))
    with Bundle(root) as bundle:
        assert bundle.store is None
        case = bundle.case(task)
        np.testing.assert_array_equal(case["node_energy"], [1.0, .5])
        np.testing.assert_array_equal(case["final_rho"], values)
        assert "files" in bundle.dependencies([task])
    assert not (root / DATABASE).exists()
