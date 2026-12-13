"""SQLite composition retains scientific coverage and producer identities."""

import csv
import json
import shutil
from copy import deepcopy

import pytest
import numpy as np

from common.experiments.plans import coverage, freeze_plan
from common.io.json import atomic_json, fingerprint, sha
from common.storage.documents import DocumentStore
from experiments.paper_theory.evidence.bundle import Bundle, export_raw
from experiments.paper_theory.evidence.composition import compose_sources
from experiments.paper_theory.evidence.design import design
from experiments.paper_theory.evidence.storage import DATABASE, OBS_NAMESPACE
from tests.experiments.test_theory_named_tasks import synthetic_records


def make_source(root, parts, *, numerical_baseline=None, measure_roles=None):
    candidate = design("main_smoke" if "measure" in parts else "smoke_matched")
    selected = []
    for kind in parts:
        task = deepcopy(next(t for t in candidate["tasks"] if t["kind"] == kind))
        if kind == "measure" and measure_roles is not None:
            task["roles"] = measure_roles
        task["id"] = kind + "_" + fingerprint({key: value for key, value in task.items() if key not in ("id", "roles")})[:20]
        selected.append(task)
    candidate["tasks"] = selected
    if numerical_baseline is not None:
        candidate["analysis_protocol"]["numerical_baseline"] = numerical_baseline
    plan = freeze_plan(root / "plan.json", candidate)
    synthetic_records(root, plan)
    return plan


def test_sqlite_composition_is_one_portable_database_and_joins_explicit_parts(tmp_path):
    micro, pair, output = (tmp_path / name for name in ("micro", "pair", "combined"))
    make_source(micro, ["micro"])
    make_source(pair, ["pair"])
    compose_sources([f"micro={micro}", f"pair={pair}"], output)
    assert [path.name for path in output.glob("*.sqlite")] == [DATABASE]
    assert not list(output.rglob("*.csv*"))
    with Bundle(output) as bundle:
        assert coverage(bundle.plan["tasks"], bundle.manifest["records"]) == {"planned": 2, "completed": 2, "missing": []}
        views = [task for task in bundle.analysis_tasks().values() if task.get("comparison")]
        assert len(views) == 1
        original = bundle.record(views[0], fields=False)
        assert set(bundle.manifest["documents"]) == {ref["document"] for entry in (
            *bundle.manifest["records"].values(), *bundle.manifest["pairs"].values()) for ref in bundle.store.references(entry)}
    micro.rename(tmp_path / "micro_offline")
    pair.rename(tmp_path / "pair_offline")
    moved = tmp_path / "moved"
    output.rename(moved)
    with Bundle(moved) as bundle:
        views = [task for task in bundle.analysis_tasks().values() if task.get("comparison")]
        assert bundle.record(views[0], fields=False) == original


def test_duplicate_sqlite_sources_count_once_and_preserve_cached_documents(tmp_path):
    raw, exported, copied, output = (tmp_path / name for name in ("raw", "exported", "copied", "combined"))
    make_source(raw, ["micro", "pair"])
    export_raw(raw, exported)
    shutil.copytree(exported, copied)
    compose_sources([str(exported), str(copied)], output)
    with DocumentStore(output / DATABASE) as store:
        store.put("test-artifacts", "retained", {"value": 7})
    compose_sources([str(exported), str(copied)], output)
    with DocumentStore(output / DATABASE, readonly=True) as store:
        assert store.get("test-artifacts", "retained") == {"value": 7}
    with Bundle(output) as bundle:
        assert len(bundle.tasks) == len(bundle.manifest["records"]) == 2
    composition = json.loads((output / "composition.json").read_text())
    assert len(composition["sources"]) == 1
    assert len(composition["sources"][0]["locations"]) == 2


def test_conflicting_producer_does_not_replace_previous_sqlite_union(tmp_path):
    raw, other, output = (tmp_path / name for name in ("raw", "other", "combined"))
    make_source(raw, ["micro"])
    shutil.copytree(raw, other)
    atomic_json(other / "micro/binding.json", {"binary_sha256": "different", "request_schema_sha256": "fixture"})
    compose_sources([str(raw)], output)
    before = {path.name: sha(path) for path in output.iterdir() if path.is_file()}
    with pytest.raises(ValueError, match="conflicting evidence or producers"):
        compose_sources([str(raw), str(other)], output)
    assert {path.name: sha(path) for path in output.iterdir() if path.is_file()} == before


def test_missing_selected_tasks_remain_in_sqlite_composition_coverage(tmp_path):
    raw, output = tmp_path / "raw", tmp_path / "combined"
    plan = make_source(raw, ["micro", "pair"])
    task = next(task for task in plan["tasks"] if task["kind"] == "pair")
    (raw / "pair/raw" / (task["id"] + ".msgpack.lz4")).unlink()
    compose_sources([str(raw)], output)
    with Bundle(output) as bundle:
        assert coverage(bundle.plan["tasks"], bundle.manifest["records"]) == {
            "planned": 2, "completed": 1, "missing": [task["id"]],
        }


def test_micro_only_source_does_not_select_its_unrelated_numerical_reference(tmp_path):
    micro, pair, numerics, output = (tmp_path / name for name in ("micro", "pair", "numerics", "combined"))
    make_source(micro, ["micro"], numerical_baseline={"bins": 161, "quadrature": 33, "dt": 1})
    make_source(pair, ["pair"], numerical_baseline={"bins": 241, "quadrature": 33, "dt": 1})
    make_source(numerics, ["measure"], numerical_baseline={"bins": 241, "quadrature": 33, "dt": 1},
                measure_roles=["numerics"])
    compose_sources([f"micro={micro}", f"pair={pair}", f"measure={numerics}"], output)
    with Bundle(output) as bundle:
        assert len([task for task in bundle.analysis_tasks().values() if task.get("comparison")]) == 1
        assert bundle.plan["analysis_protocol"]["numerical_baseline"] == {"bins": 241, "quadrature": 33, "dt": 1}


def legacy_frame_entry(root, frames, bins, alpha):
    """A schema-2 fixture, not a production CSV exporter."""
    root.mkdir(parents=True)
    keys = sorted({key for frame in frames for key, value in frame.items() if np.asarray(value).ndim == 0})
    series = root / "series.csv"
    with series.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "tau", *keys])
        writer.writerows([index, frame["time"] * alpha, *[frame.get(key, "") for key in keys]]
                        for index, frame in enumerate(frames))
    fields = {}
    for key in sorted({key for frame in frames for key, value in frame.items() if np.asarray(value).ndim}):
        arrays = {index: np.asarray(frame[key]) for index, frame in enumerate(frames) if key in frame}
        path = root / (key + ".csv")
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame", "row", *[f"v{index}" for index in range(bins)]])
            for index, array in arrays.items():
                for offset in range(0, array.size, bins):
                    row = array.ravel()[offset:offset+bins].tolist()
                    writer.writerow([index, offset//bins, *row, *[""]*(bins-len(row))])
        fields[key] = {"file": path, "width": bins,
                       "shapes": {str(index): list(value.shape) for index, value in arrays.items()}}
    return {"series": series, "arrays": fields}


def test_archived_csv_is_imported_into_sqlite_without_reexporting_csv(tmp_path):
    raw, exported, legacy, output = (tmp_path / name for name in ("raw", "exported", "legacy", "combined"))
    make_source(raw, ["micro"])
    export_raw(raw, exported)
    with Bundle(exported) as bundle:
        task = next(iter(bundle.tasks.values()))
        original_frames = bundle.frames(bundle.manifest["records"][task["id"]], fields=True)
        entry = legacy_frame_entry(legacy / "data" / task["id"], original_frames,
                                   task["parameters"]["bins"], task["parameters"]["alpha"])
        for field in entry["arrays"].values():
            field["file"] = field["file"].relative_to(legacy).as_posix()
        entry["series"] = entry["series"].relative_to(legacy).as_posix()
        metadata = bundle.manifest["records"][task["id"]]
        entry = {**metadata, **entry}
        freeze_plan(legacy / "plan.json", bundle.plan)
        atomic_json(legacy / "data_manifest.json", {
            "schema": 2, "plan_fingerprint": bundle.plan["plan_fingerprint"],
            "records": {task["id"]: entry}, "pairs": {}, "bindings": bundle.manifest["bindings"],
            "provenance": bundle.manifest["provenance"],
            "files": {path.relative_to(legacy).as_posix(): sha(path) for path in (legacy / "data").rglob("*.csv")},
        })
    compose_sources([f"micro={legacy}"], output)
    assert not list(output.rglob("*.csv*"))
    with Bundle(output) as bundle:
        restored = bundle.frames(bundle.manifest["records"][task["id"]], fields=True)
    assert len(restored) == len(original_frames)
    for old, new in zip(original_frames, restored):
        assert old.keys() == new.keys()
        for key in old:
            np.testing.assert_array_equal(old[key], new[key])


def test_a_corrupt_duplicate_source_is_authenticated_even_after_a_valid_copy(tmp_path):
    raw, exported, copied, output = (tmp_path / name for name in ("raw", "a-original", "z-corrupt", "combined"))
    make_source(raw, ["micro"])
    export_raw(raw, exported)
    shutil.copytree(exported, copied)
    manifest = json.loads((copied / "data_manifest.json").read_text())
    reference = next(iter(manifest["records"].values()))["series"]
    with DocumentStore(copied / DATABASE) as store:
        with store.connection:
            store.connection.execute("UPDATE documents SET body='{}' WHERE namespace=? AND key=?",
                                     (OBS_NAMESPACE, reference["document"]))
    with pytest.raises(ValueError, match="observation document content changed"):
        compose_sources([str(exported), str(copied)], output)
