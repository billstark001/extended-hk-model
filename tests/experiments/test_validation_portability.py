"""Relocated real SQLite/manifest chains keep their evidence and reject changes."""
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from common.io.json import atomic_json, sha
from common.io.references import resolve_path
from ehk.analysis.storage import read_table
from experiments.paper.validation.numerical_measurement import report as numerical_report
from experiments.paper.validation.pathway_metrics.alignment import core, raw
from experiments.paper.validation.pathway_metrics.alignment.portability import compatible_sources
from experiments.paper.validation.simulator_audit import runtime
from experiments.paper.validation.simulator_audit.figures import anomaly
from tests.experiments import numerical_fixtures
from tests.experiments.test_kde_approximation_report import _fixture as numerical_fixture
from tests.experiments.test_metric_comparison import _bundle, _collection
from tests.experiments.test_metric_comparison_raw import _prepared


def relocate(root, destination, monkeypatch):
    shutil.copytree(root, destination)
    mapping = destination / "relocation.json"
    atomic_json(mapping, {"schema": 1, "roots": [{"from": str(root), "to": "."}]})
    monkeypatch.setenv("EHK_PATH_MAP", str(mapping))
    # The mapped copy must be used even while the old location exists.
    return destination


def test_preparation_and_sqlite_reanalysis_resume_after_copy_and_cwd_change(tmp_path, monkeypatch):
    original = tmp_path / "original"
    original.mkdir()
    bundle = _bundle(original)
    prepared = original / "prepared"
    core.prepare([bundle], prepared)
    collected = _collection(original, prepared)
    core.compare(prepared, collected, original / "compared")
    before = {name: sha(prepared / name) for name in ("preparation.json", "preparation_inputs.json", "analysis.sqlite")}
    expected = read_table(original / "compared", "points_aligned.csv.gz")
    moved = relocate(original, tmp_path / "moved", monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(core, "_export_frame", lambda *args, **kwargs: pytest.fail("authenticated extraction/alignment repeated"))
    core.prepare([moved / "bundle"], moved / "prepared")
    core.compare(moved / "prepared", moved / "collection", moved / "compared")
    assert before == {name: sha(moved / "prepared" / name) for name in before}
    assert read_table(moved / "compared", "points_aligned.csv.gz").equals(expected)
    assert resolve_path(json.loads((moved / "prepared/preparation.json").read_text())["sources"][0]["bundle"],
                        base=moved / "prepared") == moved / "bundle"
    (moved / "bundle/data/study/runtime/binding.json").write_text("{}")
    with pytest.raises(ValueError, match="portable data changed"):
        core.prepare([moved / "bundle"], moved / "tampered")


def test_legacy_absolute_raw_rows_use_explicit_mapping_and_keep_content_checks(tmp_path, monkeypatch):
    original = tmp_path / "original"
    original.mkdir()
    prepared, path, _ = _prepared(original, monkeypatch, available=True)
    monkeypatch.setattr(raw, "_measure", lambda *args, **kwargs: numerical_fixtures.measurement(path))
    raw.collect_raw(prepared, original / "collection")
    frozen = sha(original / "collection/collection.json")
    moved = relocate(original, tmp_path / "moved", monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(raw, "_measure", lambda *args, **kwargs: pytest.fail("committed raw measurement repeated"))
    result = raw.collect_raw(moved / "preparation", moved / "collection")
    assert result.status == "complete"
    assert sha(moved / "collection/collection.json") == frozen
    (moved / "disk" / path.raw_record / "events.db").write_bytes(b"changed copied raw")
    with pytest.raises(ValueError, match="raw source files changed"):
        raw.collect_raw(moved / "preparation", moved / "collection")


def test_numerical_report_cache_survives_relocation_without_rewriting_inputs(tmp_path, monkeypatch):
    original = tmp_path / "original"
    original.mkdir()
    prepared, baseline, collection = numerical_fixture(original)
    numerical_report.report(prepared, baseline, collection, original / "report", make_figures=False)
    frozen = sha(original / "report/report_inputs.json")
    expected = read_table(original / "report", "point_errors.csv.gz")
    moved = relocate(original, tmp_path / "moved", monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(numerical_report, "_produce_report", lambda *args, **kwargs: pytest.fail("cached report recomputed"))
    numerical_report.report(moved / "preparation", moved / "baseline", moved / "collection", moved / "report", make_figures=False)
    assert frozen == sha(moved / "report/report_inputs.json")
    assert read_table(moved / "report", "point_errors.csv.gz").equals(expected)


def test_reviewed_transport_compatibility_is_exact_and_preserves_scientific_settings(tmp_path, monkeypatch):
    current = raw._source_configuration()
    recorded = replace(current, collector_sha256="1" * 64)
    monkeypatch.delenv("EHK_SOURCE_COMPATIBILITY", raising=False)
    with pytest.raises(ValueError, match="explicit reviewed"):
        compatible_sources(recorded, current)
    receipt = tmp_path / "source-compatibility.json"
    atomic_json(receipt, {"schema": 1, "sources": [{"repository_id": "model",
        "path": "experiments/paper/validation/pathway_metrics/alignment/raw.py", "old_sha256": "1" * 64,
        "new_sha256": current.collector_sha256, "reason": "transport-only"}]})
    monkeypatch.setenv("EHK_SOURCE_COMPATIBILITY", str(receipt))
    assert compatible_sources(recorded, current) == sha(receipt)
    with pytest.raises(ValueError, match="differ"):
        compatible_sources(replace(recorded, path_sampling="different numerical protocol"), current)
    with pytest.raises(ValueError, match="unreviewed"):
        compatible_sources(replace(recorded, collector_sha256="2" * 64), current)


def test_native_build_relocation_reuses_authenticated_binary_and_rejects_changed_source(tmp_path, monkeypatch):
    original = tmp_path / "original"
    source = original / "source"
    command = source / "cmd/repro-audit/main.go"
    command.parent.mkdir(parents=True)
    command.write_text("package main\nfunc main() {}\n")
    (source / "go.mod").write_text("module smp\n")
    (source / "go.sum").write_text("")
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *args, **kwargs: "test-version")
    def compile(command, **kwargs):
        target = Path(command[command.index("-o") + 1])
        target.write_bytes(b"authenticated native executable")
        target.chmod(0o755)
    monkeypatch.setattr(runtime, "_compile", compile)
    first = runtime.build(source, original / "build", march=True)
    frozen = (original / "build/build.json").read_bytes()
    moved = relocate(original, tmp_path / "moved", monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runtime, "_compile", lambda *args, **kwargs: pytest.fail("authenticated native build repeated"))
    shifted_source = moved / "separately-relocated" / "source"
    shutil.copytree(moved / "source", shifted_source)
    again = runtime.build(shifted_source, moved / "build", march=True)
    assert again["binary_sha256"] == first["binary_sha256"]
    assert Path(again["binary"]).is_relative_to(moved)
    assert (moved / "build/build.json").read_bytes() == frozen
    (shifted_source / "cmd/repro-audit/main.go").write_text("package main\nfunc main() { println(1) }\n")
    with pytest.raises(ValueError, match="source or executable changed"):
        runtime.build(shifted_source, moved / "build", march=True)


def test_anomaly_rerender_authenticates_content_instead_of_recorded_mount(tmp_path, monkeypatch):
    dataset, output = tmp_path / "dataset", tmp_path / "review"
    dataset.mkdir()
    output.mkdir()
    (dataset / "analysis.sqlite").write_bytes(b"frozen database")
    atomic_json(dataset / "study.json", {"science": "same frozen study"})
    atomic_json(output / "verification.json", {"dataset": "Z:/unavailable/old-dataset",
        "analysis_sha256": sha(dataset / "analysis.sqlite"), "study_sha256": sha(dataset / "study.json"), "outputs": {}})
    called = []
    monkeypatch.setattr(anomaly, "render", lambda p: called.append(p))
    monkeypatch.setattr(anomaly, "write_report", lambda p: None)
    anomaly.main(["--dataset", str(dataset), "--output", str(output), "--render-only"])
    assert called == [output]
    (dataset / "study.json").write_text("{}")
    with pytest.raises(ValueError, match="another dataset"):
        anomaly.main(["--dataset", str(dataset), "--output", str(output), "--render-only"])


def test_raw_mount_override_does_not_change_collection_science(tmp_path, monkeypatch):
    prepared, path, _ = _prepared(tmp_path, monkeypatch, available=True)
    monkeypatch.setattr(raw, "_measure", lambda *args, **kwargs: numerical_fixtures.measurement(path))
    output = tmp_path / "collection"
    raw.collect_raw(prepared, output, raw_roots={"staged": tmp_path / "disk"})
    frozen = sha(output / "configuration.json")
    alternate = tmp_path / "another-raw-mount"
    shutil.copytree(tmp_path / "disk", alternate)
    monkeypatch.setattr(raw, "_measure", lambda *args, **kwargs: pytest.fail("same authenticated raw measured again"))
    assert raw.collect_raw(prepared, output, raw_roots={"staged": alternate}).status == "complete"
    assert sha(output / "configuration.json") == frozen
    (alternate / path.raw_record / "events.db").write_bytes(b"different observation contents")
    with pytest.raises(ValueError, match="raw source files changed"):
        raw.collect_raw(prepared, output, raw_roots={"staged": alternate})


def test_legacy_worker_alias_is_adapted_in_memory_without_changing_receipt(tmp_path):
    from ehk.domain import to_wire
    from experiments.paper.validation.pathway_metrics.alignment.contracts import PipelinePaths, PipelineStatus
    value = PipelineStatus(schema=1, state="complete", phase="report", attempt=1,
        concurrency=2, attempts=2, make_figures=False, endpoint_complement=True,
        runner_sha256="historical", paths=PipelinePaths("prep", ".", "collection", "alignment", "report", "progress"))
    wire = to_wire(value)
    wire["workers"] = wire.pop("concurrency")
    path = tmp_path / "run_status.json"
    atomic_json(path, wire)
    frozen = path.read_bytes()
    assert core.load_contract(path, PipelineStatus) == value
    assert path.read_bytes() == frozen
