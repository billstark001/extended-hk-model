"""The published examples retain their verified seeds and use guarded SMP runs."""

import json
from dataclasses import replace

import pytest

from common.experiments.plans import read_plan
from common.io.json import atomic_json, sha
from common.runtime.failures import ProtocolError
from experiments.paper.mechanisms.pathway_formation import figure1_design as design
from experiments.paper.mechanisms.pathway_formation.design import historical_tasks
from experiments.paper.protocols import execution_tasks
from tests.storage_fixtures import write_storage_ready


def test_figure1_metadata_matches_verified_repost_variants_without_changing_legacy_cases():
    baselines = {task.coordinates.case: task for task in execution_tasks("pathway_cases")}
    tasks = design.figure1_tasks()
    assert design.SNAPSHOT_TIMES == (0.1, 0.25, 0.5, 1.0)
    for task, case in zip(tasks, design.FIGURE1_CASES, strict=True):
        original = baselines[f"baseline_{case.key}"].metadata
        expected = replace(original, UniqueName=case.name, HKParams=replace(original.HKParams, RepostRate=0.1))
        assert task.metadata == expected
    legacy = {metadata.UniqueName: metadata for metadata in historical_tasks()}
    assert legacy["s_mech_baseline_pbs"].HKParams.RepostRate == 0
    assert legacy["s_mech_baseline_sbp"].HKParams.RepostRate == 0
    tasks[0].metadata.RNG.Seed1 = "0xffffffffffffffff"
    tasks[0].metadata.HKParams.RepostRate = 0.5
    fresh = design.figure1_tasks()[0].metadata
    assert fresh.RNG.Seed1 == "0xb0a1dca8c417de98"
    assert fresh.HKParams.RepostRate == 0.1


def test_figure1_cli_runs_then_caches_and_rejects_changed_binding(tmp_path, monkeypatch):
    import smp_bindings.simulation as binding

    binary = tmp_path / "smp"
    binary.write_bytes(b"verified executable")
    calls = []

    def simulate(binary_path, base_path, metadata, show_progress, print_lock, **kwargs):
        calls.append(metadata.UniqueName)
        directory = tmp_path / "raw" / metadata.UniqueName
        directory.mkdir(parents=True)
        atomic_json(directory / "metadata.json", metadata)
        (directory / "finished-000001.msgpack").touch()
        write_storage_ready(binary_path, base_path, metadata.UniqueName)
        return metadata.UniqueName

    monkeypatch.setattr(binding, "run_simulation", simulate)
    monkeypatch.setattr(design, "execution_provenance", lambda executable: {"binary_sha256": sha(executable)})
    args = ["--run-dir", str(tmp_path / "raw"), "--smp-binary", str(binary), "--concurrency", "2"]
    first = design.main(args)
    assert first.state == "complete" and first.completed == 2
    assert set(calls) == {case.name for case in design.FIGURE1_CASES}
    control = tmp_path / "raw" / ".paper-runtime" / "figure1"
    plan = read_plan(control / "plan.json")
    assert {task["id"] for task in plan["tasks"]} == set(calls)
    assert all(task["metadata"]["RNG"] for task in plan["tasks"])
    second = design.main(args)
    assert second.completed == 2 and all(record.state == "cached" for record in second.records)
    assert len(calls) == 2
    binary.write_bytes(b"different executable")
    with pytest.raises(ProtocolError, match="binding or manifest changed"):
        design.main(args)
    assert len(calls) == 2


def test_figure1_cli_rejects_other_parameters_before_running(tmp_path, monkeypatch):
    task = design.figure1_tasks()[0]
    directory = tmp_path / task.id
    directory.mkdir()
    altered = replace(task.metadata, HKParams=replace(task.metadata.HKParams, RepostRate=0.25))
    atomic_json(directory / "metadata.json", altered)
    monkeypatch.setattr(design, "execution_provenance", lambda binary: pytest.fail("invalid raw must fail first"))
    with pytest.raises(ValueError, match="existing simulation differs in HKParams"):
        design.main(["--run-dir", str(tmp_path), "--smp-binary", str(tmp_path / "unused")])
    assert json.loads((directory / "metadata.json").read_text())["HKParams"]["RepostRate"] == 0.25
