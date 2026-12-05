"""Relocation keeps observations authenticated and I/O independent of cwd."""

import json
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from common.io.json import fingerprint, sha
from common.io.references import resolve_path
from experiments.paper.reposting.history import analysis as history_analysis
from experiments.paper.reposting.history import study as history_study
from experiments.paper.reposting.history.store import HistoryStore
from experiments.paper.reposting.natural_evolution import analysis as bridge_analysis
from experiments.paper.reposting.natural_evolution.design import observed_source, scientific_manifest, source_matches
from tests.experiments.test_bridge_dynamics_analysis import task, write_study
from tests.test_history_reposting import _analysis_dataset, _database_rows, _legacy_campaign, _source_snapshot


def test_adopted_history_resumes_and_reanalyzes_after_copy_with_old_tree_still_present(tmp_path, monkeypatch):
    original = tmp_path / "before"
    pilot, dataset = original / "pilot", original / "history/dataset"
    _legacy_campaign(pilot)
    history_study.import_legacy(pilot, dataset, profile="smoke", verify_raw=True, limit=2)
    source_before, records_before = _source_snapshot(pilot), _database_rows(dataset)
    moved = tmp_path / "different-root"
    shutil.copytree(original, moved)
    mapping = tmp_path / "locations.json"
    mapping.write_text(
        json.dumps({"schema": 1, "roots": [{"from": str(original), "to": moved.name}]}), encoding="utf-8"
    )
    monkeypatch.setenv("EHK_PATH_MAP", str(mapping))
    other = tmp_path / "unrelated-cwd"
    other.mkdir()
    monkeypatch.chdir(other)
    assert resolve_path(pilot, base=other) == moved / "pilot"
    moved_dataset = moved / "history/dataset"
    outcome = history_study.import_legacy(pilot, moved_dataset, profile="smoke", verify_raw=True)
    assert outcome["state"] == "complete" and outcome["completed"] == 6
    # Resuming the copied dataset neither writes the old database nor its raw.
    assert _database_rows(dataset) == records_before
    assert _source_snapshot(pilot) == source_before
    plan = history_study.prepare(moved_dataset, profile="smoke")
    with HistoryStore(moved_dataset, readonly=True) as store:
        first = store.get(plan["tasks"][0], plan)
    raw = resolve_path(first["raw"]["path"], base=moved_dataset)
    assert raw.is_relative_to(moved) and not Path(first["raw"]["path"]).is_absolute()
    # An intact old copy must not mask damage to the explicitly mapped input.
    raw.write_bytes(b"corrupted copied history")
    with pytest.raises(ValueError, match="gzip history changed"):
        history_study.import_legacy(pilot, moved_dataset, profile="smoke", verify_raw=True)


def test_history_full_grid_reanalysis_uses_copied_sqlite_from_another_cwd(tmp_path, monkeypatch):
    original, moved = tmp_path / "original", tmp_path / "moved"
    _analysis_dataset(original / "dataset")
    history_analysis.analyze(original / "dataset", original / "analysis")
    frozen = sha(original / "dataset/study.sqlite")
    shutil.copytree(original, moved)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    history_analysis.analyze(moved / "dataset", moved / "reanalyzed")
    assert sha(original / "dataset/study.sqlite") == frozen
    for file in (original / "analysis").glob("*.csv"):
        assert sha(file) == sha(moved / "reanalyzed" / file.name)
    before = json.loads((original / "analysis/analysis_receipt.json").read_text())
    after = json.loads((moved / "reanalyzed/analysis_receipt.json").read_text())
    assert before["source_documents"] == after["source_documents"]
    assert not Path(after["study"]).is_absolute()


def test_bridge_offline_read_and_reanalysis_follow_mapped_copy_without_raw_volume(tmp_path, monkeypatch):
    from experiments.paper.reposting.natural_evolution import study as bridge_study

    monkeypatch.setattr(bridge_study, "validate_native_collection", lambda *args, **kwargs: None)
    original, moved = tmp_path / "original", tmp_path / "relocated"
    study = write_study(original / "study", [task("one", "A")], completed=("one",))
    output = original / "analysis"
    bridge_analysis.analyze(study, output)
    original_hashes = {p.name: sha(p) for p in output.iterdir() if p.suffix in (".json", ".sqlite", ".csv")}
    shutil.copytree(original, moved)
    mapping = tmp_path / "bridge-locations.json"
    mapping.write_text(
        json.dumps({"schema": 1, "roots": [{"from": str(original), "to": moved.name}]}), encoding="utf-8"
    )
    monkeypatch.setenv("EHK_PATH_MAP", str(mapping))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    with bridge_analysis.AnalysisTables(output) as copied:
        assert copied.directory == moved / "analysis"
        assert list(copied.rows("run_metrics"))
        assert all(not Path(row["path"]).is_relative_to(original) for row in copied.binding["protected_inputs"])
    bridge_analysis.analyze(study, moved / "reanalysis")
    for name in bridge_analysis.TABLES:
        assert sha(output / (name + ".csv")) == sha(moved / "reanalysis" / (name + ".csv"))
    assert {p.name: sha(p) for p in output.iterdir() if p.name in original_hashes} == original_hashes


def test_bridge_content_identity_ignores_copy_timestamps_but_rejects_changed_bytes(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    (source / "trajectory.json").write_text("{}")
    (source / "trajectory.smpc").write_bytes(b"content-bound bulk")
    expected = observed_source(source, expected=[{"path": "trajectory.smpc", "sha256": "request-full-hash"}])
    moved = tmp_path / "moved"
    shutil.copytree(source, moved, copy_function=shutil.copy)
    current = observed_source(moved, expected=expected)
    assert source_matches(current, expected)
    (moved / "trajectory.smpc").write_bytes(b"changed same width")
    assert not source_matches(observed_source(moved, expected=expected), expected)


def test_bridge_study_identity_separates_declared_locations_from_scientific_selection():
    body = dict(
        source_selection=dict(
            dataset="data2", run_root="a/raw", primary_database="a/stats", analysis_id="actual-analysis"
        ),
        runtime=dict(
            binary="runtime/probe",
            sha256="a" * 64,
            inputs=dict(source="source-tree-digest", sources={"a.go": "b" * 64}),
        ),
        tasks=[
            dict(
                id="one",
                source="a/raw/one",
                source_fingerprint="c" * 64,
                source_files=[dict(path="trajectory.smpc", size=12, mtime_ns=100, sha256="e" * 64)],
                primary_reference=dict(database="a/stats", fingerprint="legacy-full", I_w=0.2),
            )
        ],
        protocol=dict(epsilon=0.45),
    )
    moved = deepcopy(body)
    moved["source_selection"].update(run_root="other/raw", primary_database="other/stats")
    moved["runtime"]["binary"] = "elsewhere/probe"
    moved["tasks"][0]["source"] = "other/raw/one"
    moved["tasks"][0]["source_files"][0]["mtime_ns"] = 999
    moved["tasks"][0]["primary_reference"].update(database="other/stats", fingerprint="new-full")
    assert fingerprint(scientific_manifest(body)) == fingerprint(scientific_manifest(moved))
    moved["tasks"][0]["source_fingerprint"] = "d" * 64
    assert fingerprint(scientific_manifest(body)) != fingerprint(scientific_manifest(moved))
    moved = deepcopy(body)
    moved["protocol"]["epsilon"] = 0.35
    assert fingerprint(scientific_manifest(body)) != fingerprint(scientific_manifest(moved))


def test_history_analysis_identity_excludes_only_locations_and_preserves_arrays_and_raw_hash():
    original = dict(
        raw=dict(path="old/raw.gz", sha256="a" * 64),
        provenance=dict(source_identity=dict(producer=dict(study_path="old/study", study_sha256="b" * 64))),
        indices=np.array([[0.0, 1.0], [2.0, 3.0]]),
    )
    moved = deepcopy(original)
    moved["raw"]["path"] = "new/raw.gz"
    moved["provenance"]["source_identity"]["producer"]["study_path"] = "new/study"
    from common.storage.documents import encode_document

    def digest(value):
        return fingerprint(encode_document(history_analysis._record_content(value)))

    assert digest(original) == digest(moved)
    moved["raw"]["sha256"] = "c" * 64
    assert digest(original) != digest(moved)
    moved = deepcopy(original)
    moved["indices"][1, 1] = 4
    assert digest(original) != digest(moved)
