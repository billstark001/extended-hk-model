"""Coverage, solver identity and sealed replay for moving-grid experiments."""

from collections import Counter

import numpy as np
import pytest

from common.io.json import atomic_json, fingerprint, read_json, sha
from common.runtime.failures import BatchTaskError, ProtocolError
from common.storage.documents import DocumentStore
from experiments.paper_theory.evidence import grid_audit_run as run
from experiments.paper_theory.evidence.main_design import StudyDesign, formal_settings


def test_formal_grid_uses_matched_scientific_settings_and_one_ensemble():
    settings = formal_settings(30)
    base = StudyDesign(settings).topic_base("matched")
    plan = run.design()
    assert fingerprint(plan) == "5d75e592fe679adef55464c61d6e47c6b5deca1270df4ed4c771c5e579775c1e"
    assert plan["bins"] == [81, 161, 241, 321]
    assert plan["reference_bins"] == base.bins == settings.numerical_reference_bins == 241
    assert Counter(t["kind"] for t in plan["tasks"]) == {"micro_only": 192, "pair_only": 48}
    for task in plan["tasks"]:
        p = task["parameters"]
        assert p == dict(
            base.to_dict(), bins=p["bins"], epsilon=p["epsilon"], opinion_tolerance=p["epsilon"], ratio=10.0
        )
        if task["kind"] == "micro_only":
            assert p["bins"] == plan["reference_bins"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bins": [81, 161]},
        {"bins": [80, 241]},
        {"bins": [241, 241]},
        {"epsilons": [0.2, 0.2]},
        {"horizon": 0.11},
        {"processes": 101},
    ],
)
def test_ambiguous_or_unsupported_coordinates_are_rejected(kwargs):
    with pytest.raises(ValueError):
        run.design(**kwargs)


def _observation(task):
    mass = np.zeros(task["parameters"]["bins"])
    mass[0] = 1
    result = {"initial_hash": str(task["initial_seed"])}
    frames = [{"step": step, "time": float(step)} for step in (0, 1, 5)]
    if task["kind"] == "micro_only":
        for frame in frames:
            frame.update(exact_node_energy=1, exact_edge_energy=2)
        frames[-1]["rho"] = mass
        result["frames"] = frames
    else:
        for frame in frames:
            frame.update(node_energy=1, edge_energy=2)
        frames[-1]["projected_rho"] = mass
        result["pair"] = {"frames": frames}
    return result


@pytest.fixture
def plan():
    return run.design([0.4], initials=1, processes=2, horizon=0.1, bins=[241, 321])


@pytest.fixture
def adapter(monkeypatch, plan):
    """Exercise request serialization and the real store without any Go dependencies."""
    binding = {"binary_sha256": "a" * 64, "binary": "stub", "source_fingerprint": "b" * 64}
    tasks = {t["id"]: t for t in plan["tasks"]}
    calls = []

    def solve(binary, payload, store, local):
        calls.append(payload)
        return _observation(tasks[payload["id"]])

    monkeypatch.setattr(run, "build", lambda *args: binding)
    monkeypatch.setattr(run, "population_request", lambda t, *, inspection: {"id": t["id"], "request": {}, "kind": "micro"})
    monkeypatch.setattr(run, "binary_result", solve)
    return binding, calls


def test_resume_only_missing_tasks_and_replay_without_solver_or_planning(tmp_path, monkeypatch, plan, adapter):
    _, calls = adapter
    candidate = plan["tasks"][0]["id"]
    with monkeypatch.context() as first:
        simulate = run._simulate

        def fail_large(task, *args):
            if task["id"] == candidate:
                raise RuntimeError("insufficient resources")
            return simulate(task, *args)

        first.setattr(run, "_simulate", fail_large)
        with pytest.raises(BatchTaskError, match="insufficient resources"):
            run.execute(tmp_path, plan, 2, "purego")
    assert not (tmp_path / "execution.json").exists()
    receipt = run.execute(tmp_path, plan, 2, "purego")
    assert receipt["reused"] == 3
    assert len(calls) == 4
    assert calls[-1] == {"kind": "pair_only", "id": candidate, "request": {"max_request_working_set_bytes": 1 << 30}}
    assert all(not c["request"] for c in calls[:-1])
    assert read_json(tmp_path / "request_limits.json")["override_task_ids"] == [candidate]
    assert run.execute(tmp_path, plan, 1, "purego") == receipt
    assert len(calls) == 4

    def forbidden(*args):
        raise AssertionError("unexpected call during offline verification")

    for name in ("design", "build", "population_request", "_simulate"):
        monkeypatch.setattr(run, name, forbidden)
    before = {p.name: sha(p) for p in tmp_path.iterdir() if p.is_file()}
    assert not any(name.endswith(("-wal", "-shm")) for name in before)
    assert run.verify_receipt(tmp_path, plan) == receipt
    records = run.load_records(tmp_path, run.read_plan(tmp_path))
    assert [r["task"] for r in records] == plan["tasks"]
    assert {p.name: sha(p) for p in tmp_path.iterdir() if p.is_file()} == before


def test_frozen_plan_rejects_changed_coordinates_and_coverage(tmp_path, plan):
    frozen = run.freeze(tmp_path, plan)
    with pytest.raises(ProtocolError, match="incomplete"):
        run.freeze(tmp_path, dict(plan, tasks=plan["tasks"][:-1]))
    frozen["tasks"][0]["parameters"]["epsilon"] = 0.2
    atomic_json(tmp_path / "plan.json", frozen)
    with pytest.raises(ProtocolError, match="content/hash"):
        run.read_plan(tmp_path)


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
def test_offline_reader_refuses_unmerged_changes(tmp_path, plan, adapter, suffix):
    run.execute(tmp_path, plan, 1, "purego")
    sidecar = tmp_path / (run.DATABASE + suffix)
    sidecar.write_bytes(b"unmerged")
    for action in (run.load_records, run.verify_receipt):
        with pytest.raises(ProtocolError, match="recovery"):
            action(tmp_path)
    assert sidecar.read_bytes() == b"unmerged"


def test_resume_rejects_modified_runtime_or_corrupted_rows(tmp_path, plan, adapter):
    binding, _ = adapter
    run.execute(tmp_path, plan, 2, "purego")
    binding["binary_sha256"] = "c" * 64
    with pytest.raises(ProtocolError, match="binding"):
        run.execute(tmp_path, plan, 1, "purego")
    binding["binary_sha256"] = "a" * 64
    with DocumentStore(tmp_path / run.DATABASE) as store:
        store.put(run.RAW, plan["tasks"][0]["id"], {})
    with pytest.raises(ProtocolError, match="sealed database"):
        run.verify_receipt(tmp_path)
    (tmp_path / "execution.json").unlink()
    with pytest.raises(ProtocolError, match="record or producer"):
        run.execute(tmp_path, plan, 1, "purego")


def test_runtime_limits_are_bound_to_the_completed_study(tmp_path, plan, adapter):
    run.execute(tmp_path, plan, 1, "purego")
    path = tmp_path / "request_limits.json"
    atomic_json(path, dict(read_json(path), override_task_ids=[]))
    with pytest.raises(ProtocolError, match="receipt"):
        run.verify_receipt(tmp_path, plan)
    path.unlink()
    with pytest.raises(ProtocolError, match="request limits"):
        run.execute(tmp_path, plan, 1, "purego")
    assert not path.exists()


def test_mismatched_starts_are_never_sealed(tmp_path, plan, adapter, monkeypatch):
    def simulate(task, *_):
        return dict(_observation(task), initial_hash=task["kind"])

    monkeypatch.setattr(run, "_simulate", simulate)
    with pytest.raises(ProtocolError, match="physical initial"):
        run.execute(tmp_path, plan, 1, "purego")
    assert not (tmp_path / "execution.json").exists()


def test_bad_energy_incomplete_time_and_negative_projection_are_rejected(plan):
    micro, pair = plan["tasks"][-1], plan["tasks"][0]
    result = _observation(micro)
    result["frames"][1]["exact_node_energy"] = float("nan")
    with pytest.raises(ProtocolError, match="energy"):
        run._validate(micro, result)
    result["frames"].pop(1)
    with pytest.raises(ProtocolError, match="time coverage"):
        run._validate(micro, result)
    result = _observation(pair)
    result["pair"]["frames"][-1]["projected_rho"][1] = -1e-12
    with pytest.raises(ProtocolError, match="projection"):
        run._validate(pair, result)
