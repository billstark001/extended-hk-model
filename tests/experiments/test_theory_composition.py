"""Parts, source identity and matched joins stay independent of execution batches."""

import json
import shutil
from copy import deepcopy

import numpy as np
import pytest

from common.experiments.plans import freeze_plan
from common.experiments.artifacts import ArtifactStage
from common.io.json import atomic_json, fingerprint
from common.io.records import read_record, write_record
from common.storage.documents import DocumentStore
from experiments.paper_theory.evidence.analyze import analyze
from experiments.paper_theory.evidence.bundle import Bundle, export_raw
from experiments.paper_theory.evidence.composition import compose_sources
from experiments.paper_theory.evidence.design import design
from experiments.paper_theory.evidence.storage import DATABASE
from tests.experiments.test_pair_overlay import create as create_overlay
from tests.experiments.test_pair_overlay import evidence as _overlay_evidence
from tests.experiments.test_theory_named_tasks import synthetic_records

evidence = _overlay_evidence


def table_names(directory):
    with DocumentStore(directory / DATABASE, readonly=True) as store:
        return set(ArtifactStage.load(store, namespace="theory-analysis", key="tables").names())


def table_rows(directory, name):
    with DocumentStore(directory / DATABASE, readonly=True) as store:
        return list(ArtifactStage.load(store, namespace="theory-analysis", key="tables").rows(name))


def source(tmp_path, name, kinds, *, legacy=False, changes=None):
    plan = design("smoke_matched")
    selected = []
    for kind in kinds:
        task = deepcopy(next(t for t in plan["tasks"] if t["kind"] == kind))
        if legacy:
            task.pop("execution", None)
        if changes:
            task["parameters"].update(changes)
        task["id"] = kind + "_" + fingerprint({k: v for k, v in task.items() if k not in ("id", "roles")})[:20]
        selected.append(task)
    root = tmp_path / name
    freeze_plan(root / "plan.json", {**plan, "tasks": selected})
    synthetic_records(root, {**plan, "tasks": selected})
    return root, selected


def test_source_parts_join_by_full_initial_state_and_preserve_original_tasks(tmp_path):
    old, micro = source(tmp_path, "old_micro", ["micro"], legacy=True)
    new, pair = source(tmp_path, "new_pair", ["pair"], changes={
        "opinion_method": "measure_moving", "moving_representation_version": "moving_moment_source_v1",
    })
    output = tmp_path / "analysis"
    report = analyze(output=output, sources=[f"micro={old}", f"pair={new}"])
    assert report["micro"] == report["pair"] == report["matched_comparisons"] == 1
    with Bundle(output) as bundle:
        assert bundle.tasks[micro[0]["id"]] == micro[0]
        comparisons = [t for t in bundle.analysis_tasks().values() if t.get("comparison")]
        assert len(comparisons) == 1
        record = bundle.record(comparisons[0], fields=False)
    assert record["micro_task"] == micro[0]
    assert record["task"]["parameters"] == pair[0]["parameters"]
    assert "conditional_means" in table_names(output)
    old.rename(tmp_path / "old_offline")
    new.rename(tmp_path / "new_offline")
    relocated = tmp_path / "relocated"
    shutil.copytree(output, relocated)
    assert analyze(relocated, force=True)["matched_comparisons"] == 1


def test_duplicate_source_copies_do_not_increase_sample_counts(tmp_path):
    original, _ = source(tmp_path, "original", ["micro", "pair"])
    copied = tmp_path / "copied"
    shutil.copytree(original, copied)
    output = tmp_path / "union"
    report = analyze(output=output, sources=[str(original), str(copied)])
    assert report["planned"] == report["completed"] == 2
    assert report["micro"] == report["pair"] == report["matched_comparisons"] == 1
    manifest = json.loads((output / "composition.json").read_text())
    assert len(manifest["sources"]) == 1
    assert len(manifest["sources"][0]["locations"]) == 2


def test_explicit_pair_source_never_fills_missing_matches_from_embedded_pair(tmp_path):
    old, micro = source(tmp_path, "legacy", ["micro"], legacy=True)
    new, pair = source(tmp_path, "prediction", ["pair"])
    path = new / "pair" / "raw" / (pair[0]["id"] + ".msgpack.lz4")
    record = read_record(path)
    record["result"]["initial_hash"] = "different-complete-initial-state"
    write_record(path, record["task"], record["result"])
    output = tmp_path / "unmatched"
    report = analyze(output=output, sources=[f"micro={old}", f"pair={new}"])
    assert report["matched_comparisons"] == 0
    with Bundle(output) as bundle:
        task = bundle.analysis_tasks()[micro[0]["id"]]
        assert task["unpaired"]
        assert "pair" not in bundle.record(task, fields=False)["result"]
    assert {"micro_energy", "pair_energy"}.issubset(table_names(output))
    assert "conditional_means" not in table_names(output)


@pytest.mark.parametrize("change", [{"epsilon": 0.3}, {"horizon": 0.1}])
def test_physical_or_window_mismatch_cannot_create_matched_evidence(tmp_path, change):
    micro, _ = source(tmp_path, "micro", ["micro"])
    pair, _ = source(tmp_path, "pair", ["pair"], changes=change)
    output = tmp_path / "output"
    compose_sources([f"micro={micro}", f"pair={pair}"], output)
    with Bundle(output) as bundle:
        assert not any(t.get("comparison") for t in bundle.analysis_tasks().values())


def test_different_recording_grids_allow_energy_comparisons_without_inventing_cdf_fields(tmp_path):
    micro, _ = source(tmp_path, "old_micro", ["micro"])
    prediction, _ = source(tmp_path, "new_pair", ["pair"], changes={"bins": 7})
    output = tmp_path / "analysis"
    report = analyze(output=output, sources=[f"micro={micro}", f"pair={prediction}"])
    with Bundle(output) as bundle:
        views = [t for t in bundle.analysis_tasks().values() if t.get("comparison")]
        assert report["matched_comparisons"] == len(views) == 1
        assert not views[0]["comparison_grid_compatible"]
        record = bundle.record(views[0])
    assert record["micro_task"]["parameters"]["bins"] != record["task"]["parameters"]["bins"]
    names = table_names(output)
    assert "matched_curves_by_peaks" in names
    assert not {"population_variation", "representative_fields"} & names


def test_conflicting_task_producer_is_rejected_instead_of_pooled(tmp_path):
    original, _ = source(tmp_path, "original", ["micro"])
    copied = tmp_path / "other_producer"
    shutil.copytree(original, copied)
    atomic_json(copied / "micro" / "binding.json", {"binary_sha256": "different", "request_schema_sha256": "fixture"})
    with pytest.raises(ValueError, match="conflicting evidence or producers"):
        compose_sources([str(original), str(copied)], tmp_path / "output")


def test_single_micro_part_is_useful_without_a_prediction(tmp_path):
    root, _ = source(tmp_path, "micro", ["micro"])
    report = analyze(root, tmp_path / "output")
    assert report["micro"] == 1 and report["pair"] == report["matched_comparisons"] == 0
    assert "micro_summary" in table_names(tmp_path / "output")


def test_pair_export_preserves_nested_scientific_diagnostics_and_trace_arrays(tmp_path):
    root, tasks = source(tmp_path, "pair", ["pair"])
    task = tasks[0]
    path = root / "pair" / "raw" / (task["id"] + ".msgpack.lz4")
    record = read_record(path)
    pair = record["result"]["pair"]
    pair["axis"] = np.array([-0.5, 0.5])
    pair["diagnostics"]["moving"] = {"last_step_ledger": {
        "source_expected_first": np.array([0.25, 0.75]),
        "source_expected_second": np.array([0.125, 0.625]),
    }}
    write_record(path, task, record["result"])
    output = tmp_path / "portable"
    export_raw(root, output)
    with Bundle(output) as bundle:
        restored = bundle.prediction(task, fields=False)["result"]["pair"]
    assert restored["axis"] == [-0.5, 0.5]
    assert restored["diagnostics"]["moving"]["last_step_ledger"]["source_expected_first"] == [0.25, 0.75]


def test_portable_overlay_is_an_explicit_dual_producer_analysis_source(evidence, tmp_path):
    root = tmp_path / "overlay"
    create_overlay(evidence, root)
    output = tmp_path / "analysis"
    report = analyze(output=output, sources=[str(root)])
    assert report["micro"] == report["matched_comparisons"] == 2
    assert report["pair"] == 1
    with Bundle(output) as bundle:
        comparisons = [t for t in bundle.analysis_tasks().values() if t.get("comparison")]
        assert len(comparisons) == 2
        assert all(t["micro_producer"] != t["pair_producer"] for t in comparisons)
    root.rename(tmp_path / "overlay_offline")
    assert analyze(output, force=True)["matched_comparisons"] == 2


def test_composition_manifest_is_portable_and_authenticated(tmp_path):
    root, _ = source(tmp_path, "source", ["micro", "pair"])
    output, moved = tmp_path / "output", tmp_path / "moved"
    analyze(output=output, sources=[str(root)])
    analyze(output, moved)
    assert (moved / "composition.json").read_bytes() == (output / "composition.json").read_bytes()
    manifest = json.loads((moved / "composition.json").read_text())
    manifest["sources"][0]["plan"]["profile"] = "changed"
    (moved / "composition.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="composition source manifest content changed"):
        Bundle(moved)


def test_micro_selector_does_not_import_its_legacy_paired_prediction(tmp_path):
    old, tasks = source(tmp_path, "legacy", ["micro"], legacy=True)
    output = tmp_path / "micro_only"
    report = analyze(output=output, sources=[f"micro={old}"])
    assert report["micro"] == 1 and report["matched_comparisons"] == 0
    with Bundle(output) as bundle:
        assert not bundle.manifest["pairs"]
        assert "pair" not in bundle.record(bundle.tasks[tasks[0]["id"]], fields=False)["result"]
