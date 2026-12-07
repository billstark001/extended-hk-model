"""Independent contracts for promoting the fixed-grid history pilot.

The optional command-line acceptance check compares an imported dataset with
all original JSON measurements, without running or remeasuring a trajectory::

    python tests/test_history_reposting.py --source-campaign LEGACY --dataset NEW
"""

from __future__ import annotations

import argparse
import ast
import builtins
import gzip
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

if __name__ == "__main__":
    repository = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(repository), str(repository / "src")]

from common.experiments.plans import freeze_plan, read_plan
from common.io.json import atomic_json, fingerprint, sha
from common.runtime.failures import BatchTaskError
from experiments.paper.reposting.history import design
from experiments.paper.reposting.history.store import HistoryStore

POINTS = (
    (0.005, 0.03),
    (0.005, 0.1),
    (0.01, 0.03),
    (0.01, 0.05),
    (0.01, 0.1),
    (0.03, 0.1),
    (0.03, 0.3),
    (0.05, 0.1),
    (0.05, 0.3),
    (0.1, 0.3),
    (0.1, 0.5),
    (0.3, 1.0),
)
POLICIES = ("StructureM9", "OpinionM9")
METRICS = ("rewiring_events", "normalized_rewiring_time", "subjective_index_auc", "closed_triads")
RUN_NAMESPACE = "ehk-history-runs-v1"
COMPLETION_NAMESPACE = "ehk-history-complete-v1"
SMP_SOURCE_FILES = {
    "go.mod": "1" * 64,
    "go.sum": "2" * 64,
    "model/model.go": "3" * 64,
    "recsys/opinion.go": "4" * 64,
    "recsys/structure.go": "5" * 64,
}


def _measurement_contract(*, legacy=False):
    from ehk.metrics.protocol import METRIC_PROTOCOL

    numerical = asdict(METRIC_PROTOCOL)
    metric_files = {"polarization.py": "6" * 64, "evaluation.py": "7" * 64}
    numerics_files = {"kde.py": "8" * 64}
    if legacy:
        return dict(
            protocol="canonical_adaptive_B4081_endpoint_completed_v1",
            numerical_protocol=numerical,
            source_files=metric_files,
            numerics_sources=numerics_files,
            observable_sources="9" * 64,
            audit_analysis_sha256="b" * 64,
        )
    return dict(
        schema=1,
        protocol="ehk-history-canonical-B4081-v1",
        numerical_protocol=numerical,
        provenance=dict(
            metric_sources=metric_files,
            numerics_sources=numerics_files,
            observable_source_sha256="9" * 64,
            figure5_auc_source_sha256="a" * 64,
            history_source_sha256="c" * 64,
        ),
    )


def _coordinate(task, default_policy=None):
    return (task.get("policy", default_policy), task["alpha"], task["q"], task["p"], task["history"], task["replicate"])


def _small_plan(directory):
    return freeze_plan(directory / "plan.json", design.make_plan(profile="smoke"))


def _record(directory, task, *, raw_path=None):
    """A deterministic storage fixture, not a simulated trajectory."""
    horizon = task["max_steps"]
    active = int(horizon * 0.78 / 0.8)
    raw_path = raw_path or directory / "source" / task["id"] / "history.jsonl.gz"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(gzip.compress(b'{"type":"storage-test-fixture"}\n', mtime=0))
    summary = dict(
        active_step=active,
        stop_step=horizon,
        stop_reason="max_steps",
        ip=0.875,
        is_index=1.0,
        ih=1.0,
        iw=0.5375,
        rewires=11,
        rewiring_events=11,
        mean_rewire_step=horizon / 4,
        normalized_rewiring_time=horizon / 4 / active,
        subjective_index_auc=0.2 + 0.4 * active / horizon,
        triads=17,
        closed_triads=17,
        opinion_peak_count=2,
        opinion_variance=0.125,
        separation=0.75,
        edge_concordance=1.0,
        excess_concordance=0.5,
        pair_concordance=0.5,
        outdegree_mean=8.0,
        outdegree_std=0.0,
        indegree_std=0.0,
        model_seconds=1.5,
        native_seconds=1.75,
        wall_seconds=2.0,
        measurement_seconds=0.125,
        model_seconds_per_step=1.5 / horizon,
        native_seconds_per_step=1.75 / horizon,
        initial_physical_sha256=fingerprint(["physical", task["fixture_id"]]),
        initial_rng_sha256=fingerprint(["rng", task["replicate"]]),
    )
    return dict(
        summary=summary,
        indices=np.array([[0, 0.125, 0.2, 0.1], [horizon, 0.875, 1.0, 1.0]], dtype=np.float64),
        degrees=np.column_stack(
            (np.arange(64, dtype=np.int64), np.full(64, 8, dtype=np.int64), np.full(64, 8, dtype=np.int64))
        ),
        provenance={
            "producer": {"binary_sha256": "b" * 64},
            "binding": {"binary_sha256": "b" * 64, "inputs": {"source_files": deepcopy(SMP_SOURCE_FILES)}},
            "measurement": _measurement_contract(),
            "source_study_sha256": "c" * 64,
            "source_receipt_sha256": "d" * 64,
        },
        raw={"format": "smp-history-jsonl-gzip-v1", "path": str(raw_path), "sha256": sha(raw_path)},
    )


def _assert_record_equal(actual, expected):
    assert actual["summary"] == expected["summary"]
    assert actual["provenance"] == expected["provenance"]
    assert actual["raw"] == expected["raw"]
    for name, dtype in (("indices", np.float64), ("degrees", np.int64)):
        assert actual[name].dtype == np.dtype(dtype)
        np.testing.assert_array_equal(actual[name], expected[name])


def _database_rows(directory):
    with sqlite3.connect(directory / "study.sqlite") as connection:
        return connection.execute(
            "SELECT namespace,key,body,updated_ns FROM documents ORDER BY namespace,key"
        ).fetchall()


def test_formal_plan_preserves_every_fixed_coordinate_and_exploratory_origin():
    plan = design.make_plan()
    assert plan == design.make_plan(profile="formal")
    assert plan["profile"] == "formal"
    assert len(plan["tasks"]) == len({task["id"] for task in plan["tasks"]}) == 1728
    expected = {
        (policy, alpha, q, p, history, replicate)
        for policy in POLICIES
        for alpha, q in POINTS
        for p in (0.0, 0.1, 0.25, 0.5)
        for history in (0, 2, 6)
        for replicate in range(6)
    }
    assert {_coordinate(task) for task in plan["tasks"]} == expected
    assert {task["max_steps"] for task in plan["tasks"]} == {20_000}
    for replicate in range(6):
        assert len({task["fixture_id"] for task in plan["tasks"] if task["replicate"] == replicate}) == 1
    assert len({task["fixture_id"] for task in plan["tasks"]}) == 6
    provenance = json.dumps(plan["selection"], ensure_ascii=False).lower()
    assert "explorat" in provenance and "pilot" in provenance
    assert "fixed" in provenance or "selected" in provenance


def test_policy_subset_is_declared_and_keeps_full_history_coordinates():
    plan = design.make_plan(policies=("OpinionM9",))
    assert len(plan["tasks"]) == 864
    assert {task["policy"] for task in plan["tasks"]} == {"OpinionM9"}
    assert {task["history"] for task in plan["tasks"]} == {0, 2, 6}
    with pytest.raises(ValueError):
        design.make_plan(policies=("Random",))


def test_store_requires_a_frozen_plan_and_rejects_a_different_identity(tmp_path):
    candidate = design.make_plan(profile="smoke")
    with HistoryStore(tmp_path) as store:
        with pytest.raises(ValueError):
            store.bind(candidate)
        plan = freeze_plan(tmp_path / "plan.json", candidate)
        store.bind(plan)
        forged = deepcopy(plan)
        forged["tasks"][0]["p"] = 0.25
        with pytest.raises(ValueError):
            store.bind(forged)
        other = freeze_plan(tmp_path / "other-plan.json", design.make_plan(profile="smoke", policies=("OpinionM9",)))
        with pytest.raises(ValueError):
            store.bind(other)


def test_sqlite_roundtrip_is_exact_and_identical_put_does_not_rewrite(tmp_path):
    plan = _small_plan(tmp_path)
    task = plan["tasks"][0]
    expected = _record(tmp_path, task)
    # Keep a value that would expose an unnecessary float32/CSV conversion.
    expected["summary"]["opinion_variance"] = np.nextafter(1.0, 2.0).item()
    with HistoryStore(tmp_path) as store:
        store.bind(plan)
        assert store.get(task, plan) is None
        store.put(task, plan, expected)
        _assert_record_equal(store.get(task, plan), expected)
        assert store.complete_ids(plan) == {task["id"]}
        assert len(store.runs(plan)) == 1
        before = _database_rows(tmp_path)
        store.put(task, plan, expected)
        assert _database_rows(tmp_path) == before
    assert not list(tmp_path.glob("*.csv"))
    # Canonical saved measurements remain readable with the original raw volume absent.
    Path(expected["raw"]["path"]).unlink()
    with HistoryStore(tmp_path, readonly=True) as store:
        _assert_record_equal(store.get(task, plan), expected)


@pytest.mark.parametrize("field", ("summary", "provenance", "raw", "indices"))
def test_changed_existing_record_is_rejected_without_overwriting(tmp_path, field):
    plan = _small_plan(tmp_path)
    task = plan["tasks"][0]
    expected = _record(tmp_path, task)
    with HistoryStore(tmp_path) as store:
        store.bind(plan)
        store.put(task, plan, expected)
        before = _database_rows(tmp_path)
        changed = deepcopy(expected)
        if field == "summary":
            changed[field]["closed_triads"] += 1
        elif field == "provenance":
            changed[field]["source_receipt_sha256"] = "e" * 64
        elif field == "raw":
            changed[field]["sha256"] = "f" * 64
        else:
            changed[field][-1, 1] = 0.9
        with pytest.raises(ValueError):
            store.put(task, plan, changed)
        assert _database_rows(tmp_path) == before
        _assert_record_equal(store.get(task, plan), expected)


def test_task_coordinate_cannot_be_changed_under_the_same_id(tmp_path):
    plan = _small_plan(tmp_path)
    task = plan["tasks"][0]
    with HistoryStore(tmp_path) as store:
        store.bind(plan)
        changed = {**task, "history": 6 if task["history"] != 6 else 2}
        with pytest.raises(ValueError):
            store.put(changed, plan, _record(tmp_path, changed))
        assert store.complete_ids(plan) == set()


def test_a_different_frozen_plan_cannot_read_or_add_observations(tmp_path):
    plan = _small_plan(tmp_path)
    other = freeze_plan(tmp_path / "other-plan.json", design.make_plan(profile="smoke", policies=("OpinionM9",)))
    task = other["tasks"][0]
    with HistoryStore(tmp_path) as store:
        store.bind(plan)
        before = _database_rows(tmp_path)
        with pytest.raises(ValueError):
            store.get(task, other)
        with pytest.raises(ValueError):
            store.put(task, other, _record(tmp_path, task))
        assert _database_rows(tmp_path) == before


@pytest.mark.parametrize(
    "corruption", ("missing_metric", "unordered_steps", "fractional_degree", "negative_event_count", "incomplete_cap")
)
def test_invalid_observation_never_becomes_complete(tmp_path, corruption):
    plan = _small_plan(tmp_path)
    task = plan["tasks"][0]
    record = _record(tmp_path, task)
    if corruption == "missing_metric":
        record["summary"]["subjective_index_auc"] = float("nan")
    elif corruption == "unordered_steps":
        record["indices"] = np.vstack((record["indices"], record["indices"][-1]))
    elif corruption == "fractional_degree":
        record["degrees"] = record["degrees"].astype(np.float64)
        record["degrees"][0, 1] = 1.5
    elif corruption == "negative_event_count":
        record["summary"]["rewiring_events"] = -1
    else:
        record["summary"]["stop_step"] -= 1
        record["indices"][-1, 0] -= 1
    with HistoryStore(tmp_path) as store:
        store.bind(plan)
        with pytest.raises(ValueError):
            store.put(task, plan, record)
        assert store.complete_ids(plan) == set()


def test_record_and_completion_commit_together_and_retry_cleanly(tmp_path):
    plan = _small_plan(tmp_path)
    task = plan["tasks"][0]
    record = _record(tmp_path, task)
    with HistoryStore(tmp_path) as store:
        store.bind(plan)
        with sqlite3.connect(tmp_path / "study.sqlite") as connection:
            connection.execute(
                "CREATE TRIGGER reject_history_completion BEFORE INSERT ON documents "
                f"WHEN NEW.namespace='{COMPLETION_NAMESPACE}' "
                "BEGIN SELECT RAISE(ABORT,'injected completion failure'); END"
            )
        with pytest.raises(sqlite3.IntegrityError, match="injected completion failure"):
            store.put(task, plan, record)
        assert store.get(task, plan) is None
        assert store.complete_ids(plan) == set()
        with sqlite3.connect(tmp_path / "study.sqlite") as connection:
            assert (
                connection.execute(
                    "SELECT count(*) FROM documents WHERE namespace IN (?,?)", (RUN_NAMESPACE, COMPLETION_NAMESPACE)
                ).fetchone()[0]
                == 0
            )
            connection.execute("DROP TRIGGER reject_history_completion")
        store.put(task, plan, record)
        assert store.complete_ids(plan) == {task["id"]}
        _assert_record_equal(store.get(task, plan), record)


def test_completed_marker_does_not_hide_a_changed_sqlite_record(tmp_path):
    plan = _small_plan(tmp_path)
    task = plan["tasks"][0]
    with HistoryStore(tmp_path) as store:
        store.bind(plan)
        store.put(task, plan, _record(tmp_path, task))
    with sqlite3.connect(tmp_path / "study.sqlite") as connection:
        key, body = connection.execute("SELECT key,body FROM documents WHERE namespace=?", (RUN_NAMESPACE,)).fetchone()
        document = json.loads(body)
        document["record"]["summary"]["iw"] += 0.01
        connection.execute(
            "UPDATE documents SET body=? WHERE namespace=? AND key=?", (json.dumps(document), RUN_NAMESPACE, key)
        )
    with HistoryStore(tmp_path, readonly=True) as store:
        with pytest.raises(ValueError):
            store.get(task, plan)


def test_saved_dataset_is_readable_without_bindings_or_legacy_code(tmp_path):
    plan = _small_plan(tmp_path)
    task = plan["tasks"][0]
    with HistoryStore(tmp_path) as store:
        store.bind(plan)
        store.put(task, plan, _record(tmp_path, task))
    script = r"""
import importlib.abc
import json
from pathlib import Path
import sys
class NoNativeOrLegacy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('smp_bindings', 'smp_meso_bindings',
                                'experiments.paper.validation.simulator_audit')):
            raise AssertionError('reader tried to load native/legacy code: ' + fullname)
sys.meta_path.insert(0, NoNativeOrLegacy())
from common.experiments.plans import read_plan
from experiments.paper.reposting.history.store import HistoryStore
directory = Path(sys.argv[1])
plan = read_plan(directory / 'plan.json')
with HistoryStore(directory, readonly=True) as store:
    record = store.get(plan['tasks'][0], plan)
    assert record['summary']['closed_triads'] == 17
    assert record['indices'].dtype.name == 'float64'
print('read without native bindings or legacy scripts')
"""
    repository = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join((str(repository), str(repository / "src")))}
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], cwd=tmp_path, env=environment, capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "read without native" in completed.stdout


def _legacy_campaign(directory):
    """Create six authenticated, synthetic legacy observations on the smoke plan.

    These are storage fixtures, not model outputs. The real importer still
    validates the exact production smoke coordinates, fixtures and seed scheme.
    """
    plan = design.make_plan(profile="smoke")
    parameters = plan["parameters"]
    expected = {}
    campaign = {"schema": 2, "components": {}}
    measurement = _measurement_contract(legacy=True)
    for policy, component in (("StructureM9", directory), ("OpinionM9", directory / "algorithms" / "opinionm9")):
        original_tasks = []
        for task in plan["tasks"]:
            if task["policy"] != policy:
                continue
            original = {key: value for key, value in task.items() if key != "fixture_id"}
            original["id"] = f"legacy-kh{task['history']}-r{task['replicate']:02}"
            if policy == "StructureM9":
                original.pop("policy")  # The actual original Structure study used this schema.
            original_tasks.append(original)
        config = dict(
            nodes=parameters["nodes"],
            epsilon=parameters["epsilon"],
            max_steps=parameters["max_steps"],
            namespace=parameters["seed_namespace"],
            replicates=parameters["replicates"],
            expected_initial_outdegree=parameters["expected_initial_outdegree"],
            recommendations=parameters["recommendations"],
            noise_std=parameters["noise_std"],
            random_mix_rate=parameters["random_mix_rate"],
            structure_cache=parameters["structure_cache"],
            natural_stop={
                "stable_updates": parameters["stable_updates"],
                "maximum_opinion_change_below": parameters["maximum_opinion_change_below"],
                "successful_rewires_below": parameters["successful_rewires_below"],
            },
        )
        if policy == "OpinionM9":
            config["policy"] = policy
        producer = dict(
            schema=1,
            study="synthetic legacy storage fixture",
            config=config,
            tasks=original_tasks,
            fixtures={str(r): fingerprint(design.fixture(plan, r)) for r in range(parameters["replicates"])},
            build={"binary_sha256": "b" * 64, "inputs": {"source_files": deepcopy(SMP_SOURCE_FILES)}},
            measurement=measurement,
            input_identity={
                "kind": "synthetic-unit-test",
                "figure5_auc_source_sha256": "a" * 64,
                "native_transport_source_sha256": "d" * 64,
            },
        )
        atomic_json(component / "study.json", producer)
        campaign["components"][policy] = dict(
            study_sha256=sha(component / "study.json"), policy=policy, planned=len(original_tasks)
        )
        assert sha(component / "study.json") != fingerprint(producer)
        selected = [task for task in plan["tasks"] if task["policy"] == policy]
        for task, original in zip(selected, original_tasks, strict=True):
            folder = component / "runs" / original["id"]
            request = design.request(plan, task)
            record = _record(directory, task, raw_path=folder / "history.jsonl.gz")
            physical = {**deepcopy(request["fixture"]), "step": 0}
            rng = {"seed1": request["seed1"], "seed2": request["seed2"]}
            record["summary"].update(initial_physical_sha256=fingerprint(physical), initial_rng_sha256=fingerprint(rng))
            measured = dict(
                summary=record["summary"],
                trajectories=[
                    dict(step=int(t), ip=ip, is_index=is_index, ih=ih) for t, ip, is_index, ih in record["indices"]
                ],
                degrees=[
                    dict(node=int(node), indegree=int(indegree), outdegree=int(outdegree))
                    for node, indegree, outdegree in record["degrees"]
                ],
                initial={"initial": physical, "initial_rng": rng},
            )
            atomic_json(folder / "request.json", request)
            atomic_json(folder / "measurements.json", measured)
            binding = fingerprint(dict(study_sha256=fingerprint(producer), task=original))
            files = {name: sha(folder / name) for name in ("request.json", "measurements.json", "history.jsonl.gz")}
            atomic_json(folder / "receipt.json", dict(binding_sha256=binding, files=files))
            atomic_json(
                folder / "simulation.json",
                dict(
                    binding_sha256=binding,
                    wall_seconds=record["summary"]["wall_seconds"],
                    files={key: value for key, value in files.items() if key != "measurements.json"},
                ),
            )
            expected[task["id"]] = dict(record=record, folder=folder)
    atomic_json(directory / "campaign.json", campaign)
    return expected


def _source_snapshot(directory):
    return {path.relative_to(directory).as_posix(): sha(path) for path in directory.rglob("*") if path.is_file()}


def _rewrite_legacy_producers(directory, update):
    """Keep synthetic receipt chains coherent when testing scientific validation."""
    campaign = json.loads((directory / "campaign.json").read_bytes())
    for policy, component in (("StructureM9", directory), ("OpinionM9", directory / "algorithms/opinionm9")):
        path = component / "study.json"
        producer = json.loads(path.read_bytes())
        update(producer)
        atomic_json(path, producer)
        campaign["components"][policy]["study_sha256"] = sha(path)
        for task in producer["tasks"]:
            bound = fingerprint(dict(study_sha256=fingerprint(producer), task=task))
            for name in ("receipt.json", "simulation.json"):
                path = component / "runs" / task["id"] / name
                receipt = json.loads(path.read_bytes())
                receipt["binding_sha256"] = bound
                atomic_json(path, receipt)
    atomic_json(directory / "campaign.json", campaign)


@pytest.mark.parametrize("missing", (False, True))
@pytest.mark.parametrize(
    "setting,replacement",
    (
        ("expected_initial_outdegree", 7),
        ("recommendations", 9),
        ("noise_std", 0.2),
        ("random_mix_rate", 0.2),
        ("structure_cache", False),
        ("natural_stop.stable_updates", 60),
        ("natural_stop.maximum_opinion_change_below", 1e-6),
        ("natural_stop.successful_rewires_below", 2),
    ),
)
def test_import_rejects_missing_or_changed_scientific_producer_settings(
    tmp_path, monkeypatch, setting, replacement, missing
):
    from ehk.micro import history as runtime
    from experiments.paper.reposting.history import study

    source, destination = tmp_path / "legacy", tmp_path / "adopted"
    _legacy_campaign(source)

    def amend(producer):
        target = producer["config"]
        names = setting.split(".")
        for name in names[:-1]:
            target = target[name]
        if missing:
            target.pop(names[-1])
        else:
            target[names[-1]] = replacement

    _rewrite_legacy_producers(source, amend)

    def forbidden(*args, **kwargs):
        raise AssertionError("scientific-contract validation invoked the native runtime")

    for name in ("build_history_runtime", "execute_history", "measure_history", "history_measurement_protocol"):
        monkeypatch.setattr(runtime, name, forbidden)
    with pytest.raises(ValueError, match=setting.split(".")[0]):
        study.import_legacy(source, destination, profile="smoke", limit=1)
    plan = read_plan(destination / "plan.json")
    with HistoryStore(destination, readonly=True) as store:
        assert store.complete_ids(plan) == set()


def test_legacy_import_resumes_exactly_without_executing_or_changing_its_source(tmp_path, monkeypatch):
    from ehk.micro import history as runtime
    from experiments.paper.reposting.history import study

    source, destination = tmp_path / "legacy", tmp_path / "adopted"
    expected = _legacy_campaign(source)
    before = _source_snapshot(source)

    def forbidden(*args, **kwargs):
        raise AssertionError("adoption/cache attempted native generation or remeasurement")

    for name in ("build_history_runtime", "execute_history", "measure_history", "history_measurement_protocol"):
        monkeypatch.setattr(runtime, name, forbidden)
    partial = study.import_legacy(source, destination, profile="smoke", concurrency=2, verify_raw=True, limit=2)
    assert partial["planned"] == 6 and partial["completed"] == 2
    assert partial["state"] == "partial" and len(partial["missing"]) == 4
    completed = study.import_legacy(source, destination, profile="smoke", concurrency=2, verify_raw=True)
    assert completed["completed"] == 6 and completed["state"] == "complete"
    plan = read_plan(destination / "plan.json")
    with HistoryStore(destination, readonly=True) as store:
        for task in plan["tasks"]:
            actual = store.get(task, plan)
            original = expected[task["id"]]["record"]
            assert actual["summary"] == original["summary"]
            np.testing.assert_array_equal(actual["indices"], original["indices"])
            np.testing.assert_array_equal(actual["degrees"], original["degrees"])
            assert actual["provenance"]["kind"] == "adopted-exploratory-pilot"
    rows = _database_rows(destination)
    study.import_legacy(source, destination, profile="smoke", verify_raw=True)
    assert _database_rows(destination) == rows
    outcome = study.run(destination, micro_root=tmp_path / "unavailable-runtime", concurrency=2)
    assert outcome["generated"] == 0 and outcome["completed"] == 6
    assert _source_snapshot(source) == before


def test_completed_policy_subset_does_not_claim_the_whole_plan_is_complete(tmp_path, monkeypatch):
    from ehk.micro import history as runtime
    from experiments.paper.reposting.history import study

    plan = _small_plan(tmp_path)
    with HistoryStore(tmp_path) as store:
        store.bind(plan)
        for task in plan["tasks"]:
            if task["policy"] == "OpinionM9":
                store.put(task, plan, _record(tmp_path, task))
    before = _database_rows(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("completed policy subset attempted runtime work")

    for name in ("build_history_runtime", "execute_history", "measure_history", "history_measurement_protocol"):
        monkeypatch.setattr(runtime, name, forbidden)
    monkeypatch.setattr(study, "run_isolated", forbidden)
    outcome = study.run(tmp_path, micro_root=tmp_path / "missing-runtime", policies=("OpinionM9",), concurrency=2)
    assert outcome["generated"] == 0
    assert outcome["planned"] == 6 and outcome["completed"] == 3
    assert outcome["state"] == "partial"
    expected_missing = {task["id"] for task in plan["tasks"] if task["policy"] == "StructureM9"}
    assert len(outcome["missing"]) == 3 and set(outcome["missing"]) == expected_missing
    assert _database_rows(tmp_path) == before


def test_resume_runs_only_missing_tasks_and_keeps_imported_timings(tmp_path, monkeypatch):
    from ehk.micro import history as runtime
    from experiments.paper.reposting.history import study

    source, destination = tmp_path / "legacy", tmp_path / "adopted"
    expected = _legacy_campaign(source)
    study.import_legacy(source, destination, profile="smoke", limit=2)
    plan = read_plan(destination / "plan.json")
    with HistoryStore(destination, readonly=True) as store:
        imported = store.complete_ids(plan)
    calls, builds = [], []
    public_measurement = _measurement_contract()
    public_measurement["provenance"]["history_source_sha256"] = "e" * 64
    protocol_calls = []

    def build(*args, **kwargs):
        builds.append(1)
        return {
            "binary": "synthetic-native-never-executed",
            "binary_sha256": "e" * 64,
            # A new transport executable and cross-platform path spelling are
            # compatible when the underlying production SMP sources are identical.
            "inputs": {"source_files": {key.replace("/", "\\"): value for key, value in SMP_SOURCE_FILES.items()}},
        }

    def isolated(function, job):
        task = job["task"]
        calls.append(task["id"])
        assert task["id"] not in imported
        record = deepcopy(expected[task["id"]]["record"])
        record["summary"]["wall_seconds"] = 9.0
        record["provenance"] = {
            "kind": "synthetic-run-unit-test",
            "binding": job["binding"],
            "measurement": deepcopy(public_measurement),
        }
        return record

    monkeypatch.setattr(runtime, "build_history_runtime", build)

    def measurement_protocol():
        protocol_calls.append(1)
        return deepcopy(public_measurement)

    monkeypatch.setattr(runtime, "history_measurement_protocol", measurement_protocol)
    monkeypatch.setattr(study, "run_isolated", isolated)
    partial = study.run(destination, micro_root=tmp_path / "no-runtime", concurrency=2, limit=2)
    assert partial["generated"] == 2 and partial["completed"] == 4
    completed = study.run(destination, micro_root=tmp_path / "no-runtime", concurrency=2)
    assert completed["generated"] == 2 and completed["completed"] == 6
    prior_protocol_calls = len(protocol_calls)
    cached = study.run(destination, micro_root=tmp_path / "no-runtime", concurrency=2)
    assert cached["generated"] == 0 and len(builds) == 2
    assert len(protocol_calls) == prior_protocol_calls
    assert len(calls) == len(set(calls)) == 4
    with HistoryStore(destination, readonly=True) as store:
        for task in plan["tasks"]:
            value = store.get(task, plan)["summary"]["wall_seconds"]
            assert value == (2.0 if task["id"] in imported else 9.0)


@pytest.mark.parametrize("source_change", ("different_hash", "missing_manifest", "empty_manifest"))
def test_partial_adoption_rejects_new_smp_producers_before_running_missing_tasks(tmp_path, monkeypatch, source_change):
    from ehk.micro import history as runtime
    from experiments.paper.reposting.history import study

    source, destination = tmp_path / "legacy", tmp_path / "adopted"
    _legacy_campaign(source)
    study.import_legacy(source, destination, profile="smoke", limit=2)
    plan = read_plan(destination / "plan.json")
    with HistoryStore(destination, readonly=True) as store:
        imported = store.complete_ids(plan)
        original = {task["id"]: store.get(task, plan)["summary"] for task in plan["tasks"] if task["id"] in imported}
    inputs = {"source_files": deepcopy(SMP_SOURCE_FILES)}
    if source_change == "different_hash":
        inputs["source_files"]["recsys/opinion.go"] = "f" * 64
    elif source_change == "missing_manifest":
        inputs.pop("source_files")
    else:
        inputs["source_files"] = {}
    binding = {"binary": "synthetic-native-never-executed", "binary_sha256": "e" * 64, "inputs": inputs}
    builds = []

    def build(*args, **kwargs):
        builds.append(1)
        return binding

    def forbidden(*args, **kwargs):
        raise AssertionError("incompatible production SMP sources reached native execution")

    monkeypatch.setattr(runtime, "build_history_runtime", build)
    monkeypatch.setattr(runtime, "history_measurement_protocol", _measurement_contract)
    monkeypatch.setattr(runtime, "execute_history", forbidden)
    monkeypatch.setattr(runtime, "measure_history", forbidden)
    monkeypatch.setattr(study, "run_isolated", forbidden)
    with pytest.raises(ValueError, match="SMP source"):
        study.run(destination, micro_root=tmp_path / "unused-runtime", concurrency=2)
    assert builds == [1]
    with HistoryStore(destination, readonly=True) as store:
        assert store.complete_ids(plan) == imported
        for task in plan["tasks"]:
            if task["id"] in imported:
                assert store.get(task, plan)["summary"] == original[task["id"]]


@pytest.mark.parametrize(
    "change",
    (
        "revision",
        "bins",
        "endpoint",
        "missing_numerical",
        "metric_source",
        "numerics_source",
        "observable_source",
        "auc_source",
    ),
)
def test_partial_adoption_rejects_new_measurement_contract_before_native_work(tmp_path, monkeypatch, change):
    from ehk.micro import history as runtime
    from experiments.paper.reposting.history import study

    source, destination = tmp_path / "legacy", tmp_path / "adopted"
    _legacy_campaign(source)
    study.import_legacy(source, destination, profile="smoke", limit=2)
    plan = read_plan(destination / "plan.json")
    with HistoryStore(destination, readonly=True) as store:
        original_ids = store.complete_ids(plan)
        original = {
            task["id"]: store.get(task, plan)["summary"] for task in plan["tasks"] if task["id"] in original_ids
        }
    protocol = _measurement_contract()
    if change == "revision":
        protocol["numerical_protocol"]["revision"] += 1
    elif change == "bins":
        protocol["numerical_protocol"]["distance_kde"]["bins"] = 8161
    elif change == "endpoint":
        protocol["numerical_protocol"]["endpoint_complement"] = False
    elif change == "missing_numerical":
        protocol.pop("numerical_protocol")
    elif change == "metric_source":
        protocol["provenance"]["metric_sources"]["polarization.py"] = "f" * 64
    elif change == "numerics_source":
        protocol["provenance"]["numerics_sources"]["kde.py"] = "f" * 64
    elif change == "observable_source":
        protocol["provenance"]["observable_source_sha256"] = "f" * 64
    else:
        protocol["provenance"]["figure5_auc_source_sha256"] = "f" * 64
    binding = {
        "binary": "synthetic-native-never-executed",
        "binary_sha256": "e" * 64,
        "inputs": {"source_files": deepcopy(SMP_SOURCE_FILES)},
    }

    def forbidden(*args, **kwargs):
        raise AssertionError("incompatible measurement contract reached native work")

    monkeypatch.setattr(runtime, "build_history_runtime", lambda *args, **kwargs: binding)
    monkeypatch.setattr(runtime, "history_measurement_protocol", lambda: deepcopy(protocol))
    monkeypatch.setattr(runtime, "execute_history", forbidden)
    monkeypatch.setattr(runtime, "measure_history", forbidden)
    monkeypatch.setattr(study, "run_isolated", forbidden)
    with pytest.raises(ValueError, match="measurement"):
        study.run(destination, micro_root=tmp_path / "unused-runtime", concurrency=2)
    with HistoryStore(destination, readonly=True) as store:
        assert store.complete_ids(plan) == original_ids
        for task in plan["tasks"]:
            if task["id"] in original_ids:
                assert store.get(task, plan)["summary"] == original[task["id"]]


@pytest.mark.parametrize("inconsistent", (False, True))
def test_cached_native_records_use_only_their_internal_measurement_contract(tmp_path, monkeypatch, inconsistent):
    from ehk.micro import history as runtime
    from experiments.paper.reposting.history import study

    plan = _small_plan(tmp_path)
    with HistoryStore(tmp_path) as store:
        store.bind(plan)
        for index, task in enumerate(plan["tasks"]):
            record = _record(tmp_path, task)
            if inconsistent and index == 0:
                record["provenance"]["measurement"]["numerical_protocol"]["revision"] += 1
            store.put(task, plan, record)
    before = _database_rows(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("cached data consulted the currently installed measurement/runtime")

    for name in ("build_history_runtime", "execute_history", "measure_history", "history_measurement_protocol"):
        monkeypatch.setattr(runtime, name, forbidden)
    monkeypatch.setattr(study, "run_isolated", forbidden)
    if inconsistent:
        with pytest.raises(ValueError, match="measurement"):
            study.run(tmp_path, micro_root=tmp_path / "unused-runtime")
    else:
        outcome = study.run(tmp_path, micro_root=tmp_path / "unused-runtime")
        assert outcome["generated"] == 0 and outcome["completed"] == 6 and outcome["state"] == "complete"
    assert _database_rows(tmp_path) == before


@pytest.mark.parametrize("update_receipt", (False, True))
def test_import_rejects_changed_source_even_with_a_new_self_consistent_receipt(tmp_path, update_receipt):
    from experiments.paper.reposting.history import study

    source, destination = tmp_path / "legacy", tmp_path / "adopted"
    expected = _legacy_campaign(source)
    study.import_legacy(source, destination, profile="smoke", limit=1)
    plan = read_plan(destination / "plan.json")
    first = plan["tasks"][0]
    folder = expected[first["id"]]["folder"]
    path = folder / "measurements.json"
    measured = json.loads(path.read_bytes())
    measured["summary"]["closed_triads"] += 1
    atomic_json(path, measured)
    if update_receipt:
        receipt_path = folder / "receipt.json"
        receipt = json.loads(receipt_path.read_bytes())
        receipt["files"]["measurements.json"] = sha(path)
        atomic_json(receipt_path, receipt)
    before = _database_rows(destination)
    with pytest.raises(ValueError, match="changed"):
        study.import_legacy(source, destination, profile="smoke")
    assert _database_rows(destination) == before
    with HistoryStore(destination, readonly=True) as store:
        assert store.get(first, plan)["summary"]["closed_triads"] == 17


def test_import_rejects_rehashed_request_with_the_wrong_history(tmp_path):
    from experiments.paper.reposting.history import study

    source, destination = tmp_path / "legacy", tmp_path / "adopted"
    expected = _legacy_campaign(source)
    first = design.make_plan(profile="smoke")["tasks"][0]
    folder = expected[first["id"]]["folder"]
    path = folder / "request.json"
    request = json.loads(path.read_bytes())
    request["history"] = 6
    atomic_json(path, request)
    for name in ("receipt.json", "simulation.json"):
        path = folder / name
        receipt = json.loads(path.read_bytes())
        receipt["files"]["request.json"] = sha(folder / "request.json")
        atomic_json(path, receipt)
    with pytest.raises(ValueError, match="request"):
        study.import_legacy(source, destination, profile="smoke", limit=1)
    plan = read_plan(destination / "plan.json")
    with HistoryStore(destination, readonly=True) as store:
        assert store.complete_ids(plan) == set()


def test_import_does_not_silently_truncate_fractional_degrees(tmp_path):
    from experiments.paper.reposting.history import study

    source, destination = tmp_path / "legacy", tmp_path / "adopted"
    expected = _legacy_campaign(source)
    first = design.make_plan(profile="smoke")["tasks"][0]
    folder = expected[first["id"]]["folder"]
    path = folder / "measurements.json"
    measured = json.loads(path.read_bytes())
    measured["degrees"][0]["indegree"] = 1.5
    atomic_json(path, measured)
    receipt_path = folder / "receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    receipt["files"]["measurements.json"] = sha(path)
    atomic_json(receipt_path, receipt)
    with pytest.raises(ValueError):
        study.import_legacy(source, destination, profile="smoke", limit=1)
    plan = read_plan(destination / "plan.json")
    with HistoryStore(destination, readonly=True) as store:
        assert store.complete_ids(plan) == set()


def test_optional_raw_rehash_detects_same_size_source_corruption(tmp_path):
    from experiments.paper.reposting.history import study

    source, destination = tmp_path / "legacy", tmp_path / "adopted"
    expected = _legacy_campaign(source)
    study.import_legacy(source, destination, profile="smoke", verify_raw=True, limit=1)
    first = design.make_plan(profile="smoke")["tasks"][0]
    path = expected[first["id"]]["folder"] / "history.jsonl.gz"
    original = path.read_bytes()
    changed = bytearray(original)
    changed[len(changed) // 2] ^= 1
    path.write_bytes(changed)
    assert path.stat().st_size == len(original)
    before = _database_rows(destination)
    with pytest.raises(ValueError, match="history changed"):
        study.import_legacy(source, destination, profile="smoke", verify_raw=True)
    assert _database_rows(destination) == before


def test_import_requires_complete_run_receipts_and_never_substitutes_csv(tmp_path):
    from experiments.paper.reposting.history import study

    source, destination = tmp_path / "legacy", tmp_path / "adopted"
    expected = _legacy_campaign(source)
    first = design.make_plan(profile="smoke")["tasks"][0]
    (expected[first["id"]]["folder"] / "receipt.json").unlink()
    table = source / "tables" / "runs.csv"
    table.parent.mkdir()
    table.write_text("id,closed_triads\nlegacy-kh0-r00,17\n", encoding="utf-8")
    with pytest.raises((FileNotFoundError, ValueError, BatchTaskError)):
        study.import_legacy(source, destination, profile="smoke", limit=1)
    plan = read_plan(destination / "plan.json")
    with HistoryStore(destination, readonly=True) as store:
        assert store.complete_ids(plan) == set()


def _analysis_dataset(directory, *, mismatched_certificate=False):
    """A declared 144-run numerical oracle; no generated model histories."""
    candidate = design.make_plan(profile="formal")
    candidate["parameters"]["points"] = [[0.05, 0.1]]
    candidate["tasks"] = [task for task in candidate["tasks"] if (task["alpha"], task["q"]) == (0.05, 0.1)]
    plan = freeze_plan(directory / "plan.json", candidate)
    offsets = dict(zip(METRICS, (17.0, 0.0625, 0.125, 200.0)))
    with HistoryStore(directory) as store:
        store.bind(plan)
        for task in plan["tasks"]:
            record = _record(directory, task)
            r, h = task["replicate"], task["history"]
            pi = (0.0, 0.1, 0.25, 0.5).index(task["p"])
            # Grid variation is deliberately not an independent source of repetitions.
            history_effect = h * (r + 1) + pi * h / 2
            values = dict(
                rewiring_events=1000 + 37 * r + 500 * pi + history_effect,
                normalized_rewiring_time=0.125 + r / 128 + pi / 32 + history_effect / 1024,
                subjective_index_auc=0.375 + r / 256 + pi / 64 + history_effect / 2048,
                closed_triads=10000 + 137 * r + 900 * pi + 11 * history_effect,
            )
            if task["policy"] == "OpinionM9":
                values = {metric: value + offsets[metric] for metric, value in values.items()}
            record["summary"].update(values)
            record["summary"].update(
                rewires=values["rewiring_events"],
                triads=values["closed_triads"],
                mean_rewire_step=values["normalized_rewiring_time"] * record["summary"]["active_step"],
            )
            record["degrees"] = np.column_stack(
                (np.arange(500, dtype=np.int64), np.full(500, 15, dtype=np.int64), np.full(500, 15, dtype=np.int64))
            )
            record["summary"].update(outdegree_mean=15.0, outdegree_std=0.0, indegree_std=0.0)
            if mismatched_certificate and task["policy"] == "OpinionM9" and r == 0 and h == 2 and pi == 0:
                record["summary"]["initial_physical_sha256"] = "f" * 64
            store.put(task, plan, record)
    return plan, offsets


def test_analysis_uses_sqlite_without_raw_csv_or_legacy_runtime_and_exports_current_metrics(tmp_path):
    import pandas as pd

    from common.storage.documents import DocumentStore
    from common.storage.tables import read_document_table

    dataset, output = tmp_path / "dataset", tmp_path / "derived"
    plan, offsets = _analysis_dataset(dataset)
    assert len(plan["tasks"]) == 144
    raw_root = (dataset / "source").resolve()
    assert raw_root.is_relative_to(tmp_path.resolve())
    shutil.rmtree(raw_root)
    # Existing CSVs are misleading display artifacts, never source observations.
    (dataset / "runs.csv").write_text("unusable csv source\n", encoding="utf-8")
    (dataset / "means.csv").write_text("unusable csv means\n", encoding="utf-8")
    script = r"""
import importlib.abc
import sys
class NoRuntimeOrLegacy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('smp_bindings', 'smp_meso_bindings', 'ehk.micro.history',
                'experiments.paper.validation.simulator_audit',
                'experiments.paper.reposting.history.legacy')):
            raise AssertionError('analysis loaded raw/legacy runtime: ' + fullname)
sys.meta_path.insert(0, NoRuntimeOrLegacy())
import pandas as pd
def no_csv(*args, **kwargs):
    raise AssertionError('analysis substituted CSV for canonical SQLite')
pd.read_csv = no_csv
from experiments.paper.reposting.history.analysis import analyze
result = analyze(sys.argv[1], sys.argv[2])
assert result['completed_runs'] == 144
assert result['independent_blocks'] == 6
print('analyzed canonical SQLite without raw, CSV inputs or a runtime')
"""
    repository = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join((str(repository), str(repository / "src")))}
    completed = subprocess.run(
        [sys.executable, "-c", script, str(dataset), str(output)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    means = pd.read_csv(output / "means.csv", float_precision="round_trip")
    additional = pd.read_csv(output / "means_additional.csv", float_precision="round_trip")
    contrasts = pd.read_csv(output / "policy_contrasts.csv", float_precision="round_trip")
    current_metrics = set(METRICS) - {"subjective_index_auc"}
    assert set(means.metric) == set(contrasts.metric) == current_metrics
    assert len(means) == 2 * 3 * 4 * 3 == 72
    assert len(contrasts) == 3 * 4 * 3 == 36
    assert not means.duplicated(["policy", "kh", "p", "metric"]).any()
    assert not contrasts.duplicated(["kh", "p", "metric"]).any()
    assert means.n_blocks.eq(6).all() and means.n_runs.eq(6).all()
    assert contrasts.n_blocks.eq(6).all()
    assert len(additional) == 48 and set(additional.metric) == {"mean_rewire_step", "first_attainment_is_0p8"}
    assert not additional.duplicated(["policy", "kh", "p", "metric"]).any()
    assert additional.n_blocks.eq(6).all() and additional.n_runs.eq(6).all()
    for metric, difference in offsets.items():
        if metric == "subjective_index_auc":
            continue
        selected = contrasts[contrasts.metric == metric]
        for field in ("mean_difference", "ci95_low", "ci95_high"):
            np.testing.assert_array_equal(selected[field].to_numpy(), np.full(12, difference))

    # The canonical derived SQLite tables and the public CSV exports agree exactly.
    with DocumentStore(output / "analysis.sqlite", readonly=True) as database:
        pd.testing.assert_frame_equal(read_document_table(database, "means"), means, check_dtype=False)
        pd.testing.assert_frame_equal(read_document_table(database, "means_additional"), additional, check_dtype=False)
        pd.testing.assert_frame_equal(read_document_table(database, "policy_contrasts"), contrasts, check_dtype=False)
    receipt = json.loads((output / "analysis_receipt.json").read_bytes())
    assert receipt["completed_runs"] == 144 and receipt["independent_blocks"] == 6
    assert receipt["independent_unit"] == "initial-state seed block"
    absolute = additional[(additional.policy == "StructureM9") & (additional.kh == 0) & (additional.p == 0)
                          & (additional.metric == "mean_rewire_step")].iloc[0]
    expected_absolute = 19500 * (0.125 + 2.5 / 128)
    absolute_half_width = 19500 / 128 * 2.570581835636314 * (3.5 / 6) ** 0.5
    assert absolute.n_blocks == 6 and absolute["mean"] == expected_absolute
    assert absolute.ci95_low == pytest.approx(expected_absolute - absolute_half_width, rel=1e-12)
    assert absolute.ci95_high == pytest.approx(expected_absolute + absolute_half_width, rel=1e-12)

    # Independent hand calculation: six replicate effects averaged across four p
    # conditions. Treating the 24 cell differences as independent gives a narrower CI.
    effects = pd.read_csv(output / "history_effects.csv", float_precision="round_trip")
    selected = effects[
        (effects.scope == "overall")
        & (effects.policy == "StructureM9")
        & (effects.kh == 2)
        & (effects.metric == "rewiring_events")
    ]
    assert len(selected) == 1
    row = selected.iloc[0]
    expected_mean = 8.5  # mean_r[2*(r+1) + mean_p(p_index)]
    expected_half_width = 2.570581835636314 * 2 * (3.5 / 6) ** 0.5
    assert row.n_blocks == 6
    assert row.mean_difference == expected_mean
    assert row.ci95_low == pytest.approx(expected_mean - expected_half_width, rel=1e-12)
    assert row.ci95_high == pytest.approx(expected_mean + expected_half_width, rel=1e-12)
    interactions = pd.read_csv(output / "p_interactions.csv", float_precision="round_trip")
    row = interactions[
        (interactions.policy == "StructureM9")
        & (interactions.kh == 2)
        & (interactions.p == 0.5)
        & (interactions.metric == "rewiring_events")
    ].iloc[0]
    assert row.n_blocks == 6
    assert row.mean_difference == row.ci95_low == row.ci95_high == 3.0


def test_analysis_refuses_complete_but_physically_unmatched_policy_pairs(tmp_path):
    from experiments.paper.reposting.history.analysis import analyze

    dataset, output = tmp_path / "dataset", tmp_path / "derived"
    _analysis_dataset(dataset, mismatched_certificate=True)
    with pytest.raises(ValueError, match="different actual initial"):
        analyze(dataset, output)
    assert not (output / "analysis_receipt.json").exists()


def test_analysis_refuses_incomplete_sqlite_even_if_csvs_claim_completion(tmp_path):
    from experiments.paper.reposting.history.analysis import analyze

    dataset, output = tmp_path / "dataset", tmp_path / "derived"
    plan = _small_plan(dataset)
    task = plan["tasks"][0]
    with HistoryStore(dataset) as store:
        store.bind(plan)
        store.put(task, plan, _record(dataset, task))
    (dataset / "runs.csv").write_text("completed_runs\n6\n", encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        analyze(dataset, output)
    assert not (output / "analysis_receipt.json").exists()


def test_first_attainment_analysis_reads_saved_is_column_and_excludes_consensus():
    from experiments.paper.reposting.history.analysis import _attainment

    record = {"summary": {"opinion_peak_count": 2, "subjective_index_auc": .999},
              "indices": np.array([[0, .9, .1, .2], [8, .9, .5, .2], [20, .9, .9, .2]])}
    observed = _attainment(record)
    assert observed["attainment_eligible"] and observed["attainment_reached"]
    assert observed["first_attainment_is_0p8"] == pytest.approx(17)
    assert observed["attainment_lower_step"] == 8 and observed["attainment_upper_step"] == 20
    record["summary"]["opinion_peak_count"] = 1
    consensus = _attainment(record)
    assert not consensus["attainment_eligible"] and not consensus["attainment_reached"]
    assert np.isnan(consensus["first_attainment_is_0p8"])
    record["summary"]["opinion_peak_count"] = 2
    record["indices"][-1, 2] = .7
    unreached = _attainment(record)
    assert unreached["attainment_eligible"] and not unreached["attainment_reached"]
    assert np.isnan(unreached["first_attainment_is_0p8"])


def test_first_attainment_analysis_preserves_equal_seed_weight_and_records_missing_blocks():
    import pandas as pd

    from experiments.paper.reposting.history.analysis import _attainment_tables

    records = []
    for replicate in range(6):
        for cell in range(2):
            eligible = not (replicate == 5 and cell == 1)
            reached = eligible and not (replicate == 0 and cell == 1)
            records.append(dict(policy="OpinionM9", kh=6, p=.1, replicate=replicate,
                                attainment_eligible=eligible, attainment_reached=reached,
                                first_attainment_is_0p8=10*(replicate+1)+10*cell if reached else np.nan))
    runs = pd.DataFrame(records)
    blocks, means = _attainment_tables(runs, 6)
    row = means.iloc[0]
    expected_blocks = np.array([10., 25., 35., 45., 55., 60.])
    assert row["mean"] == pytest.approx(expected_blocks.sum()/6)
    half_width = 2.570581835636314 * np.sqrt(((expected_blocks-expected_blocks.mean())**2).sum()/5)/np.sqrt(6)
    assert row.ci95_low == pytest.approx(expected_blocks.mean()-half_width)
    assert row.ci95_high == pytest.approx(expected_blocks.mean()+half_width)
    assert (row.n_runs, row.n_eligible, row.n_reached, row.n_unreached, row.n_excluded, row.n_blocks) == (12,11,10,1,1,6)
    assert row["mean"] != pytest.approx(runs.first_attainment_is_0p8.mean())
    assert len(blocks) == 6 and blocks.n_unreached.sum() == 1
    runs.loc[runs.replicate == 0, "attainment_reached"] = False
    runs.loc[runs.replicate == 0, "first_attainment_is_0p8"] = np.nan
    blocks, means = _attainment_tables(runs, 6)
    assert means.iloc[0].n_blocks == 5
    assert np.isnan(means.iloc[0].ci95_low) and np.isnan(means.iloc[0].ci95_high)
    assert blocks.loc[blocks.replicate == 0, "n_reached"].item() == 0


def test_history_owner_has_no_fixed_paper_repository_or_artifact_paths():
    owner = Path(design.__file__).parent
    for path in owner.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value.replace("\\", "/").lower()
                assert "extended-hk-model-paper/" not in value, path.name
                assert "/artifacts/" not in value, path.name


def test_from_zero_full_figure_grid_uses_code_seeds_and_mock_observations_only(tmp_path, monkeypatch):
    """Architecture smoke over 1728 cells; these are NOT new scientific simulations.

    Keep the full publication grid, but use 64-node fixtures and deterministic
    public-runtime mocks. Nothing is adopted from a previous run or CSV.
    """
    from ehk.micro import history as runtime
    from experiments.paper.reposting.history import __main__ as cli
    from experiments.paper.reposting.history import legacy, study

    dataset, derived, figures = tmp_path / "new-study", tmp_path / "new-analysis", tmp_path / "new-figures"
    original_factory = design.make_plan

    def architecture_plan(profile="formal", policies=None):
        candidate = original_factory(profile, policies)
        candidate["parameters"].update(
            nodes=64,
            expected_initial_outdegree=8,
            max_steps=32,
            seed_namespace="history-from-zero-architecture-smoke-not-scientific",
        )
        for task in candidate["tasks"]:
            task["max_steps"] = 32
        candidate["selection"]["architecture_smoke"] = True
        candidate["selection"]["purpose"] = "Mock pipeline coverage only; not a scientific replication"
        return candidate

    def forbidden(*args, **kwargs):
        raise AssertionError("from-zero workflow consulted historical inputs or executed native simulation")

    for name in ("source_cases", "authenticated_source", "import_record"):
        monkeypatch.setattr(legacy, name, forbidden)
    monkeypatch.setattr(runtime, "execute_history", forbidden)
    monkeypatch.setattr(runtime, "measure_history", forbidden)
    monkeypatch.setattr(design, "make_plan", architecture_plan)
    binding = {
        "binary": "mock-public-runtime-never-launched",
        "binary_sha256": "e" * 64,
        "inputs": {"source_files": deepcopy(SMP_SOURCE_FILES)},
    }
    monkeypatch.setattr(runtime, "build_history_runtime", lambda *args, **kwargs: deepcopy(binding))
    monkeypatch.setattr(runtime, "history_measurement_protocol", _measurement_contract)
    generated = []

    def generate_observation(function, job):
        # The only initial condition is the newly generated code/seed fixture.
        plan, task = job["plan"], job["task"]
        request = design.request(plan, task)
        physical = {**deepcopy(request["fixture"]), "step": 0}
        opinions = np.asarray(physical["opinions"])
        edges = np.asarray(physical["edges"], dtype=np.int64).reshape(-1, 2)
        n = len(physical["nodes"])
        assert n == 64 and task["max_steps"] == 32
        indegree = np.bincount(edges[:, 1], minlength=n)
        outdegree = np.bincount(edges[:, 0], minlength=n)
        policy = int(task["policy"] == "OpinionM9")
        h, p = task["history"], task["p"]
        seed_value = int(request["seed1"], 16) % 23
        record = _record(dataset, task)
        record["degrees"] = np.column_stack((np.arange(n), indegree, outdegree)).astype(np.int64)
        summary = record["summary"]
        events = int(len(edges) + 100 + seed_value + 100 * task["q"] + 10 * h + 17 * policy)
        triads = int(2000 + 2 * len(edges) + 100 * h + 400 * p + 200 * policy)
        timing = 0.02 + abs(float(opinions.mean())) / 4 + p / 5 + h / 512 + policy / 128
        summary.update(
            rewires=events,
            rewiring_events=events,
            triads=triads,
            closed_triads=triads,
            normalized_rewiring_time=timing,
            mean_rewire_step=timing * summary["active_step"],
            subjective_index_auc=0.45 + float(opinions.var()) / 10 + p / 10 + h / 256 + policy / 32,
            initial_physical_sha256=fingerprint(physical),
            initial_rng_sha256=fingerprint({"seed1": request["seed1"], "seed2": request["seed2"]}),
            outdegree_mean=float(outdegree.mean()),
            outdegree_std=float(outdegree.std()),
            indegree_std=float(indegree.std()),
        )
        record["provenance"] = dict(
            kind="mock-from-code-architecture-observation-not-scientific",
            binding=deepcopy(job["binding"]),
            measurement=_measurement_contract(),
            request_fingerprint=fingerprint(request),
        )
        path = Path(record["raw"]["path"])
        path.write_bytes(
            gzip.compress(
                json.dumps(
                    {"architecture_mock": True, "request_fingerprint": fingerprint(request), "summary": summary},
                    sort_keys=True,
                ).encode("utf-8"),
                mtime=0,
            )
        )
        record["raw"]["sha256"] = sha(path)
        generated.append(task["id"])
        return record

    monkeypatch.setattr(study, "run_isolated", generate_observation)

    def guarded_open(original):
        def open_without_old_inputs(file, *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)):
                name = os.fsdecode(os.fspath(file)).replace("\\", "/").lower()
                padded = "/" + name.strip("/") + "/"
                forbidden_paths = (
                    "/extended-hk-model-paper/",
                    "/artifacts/",
                    "/researchdata/ehk/original/",
                    "/researchdata/ehk/exploratory/",
                )
                assert not any(marker in padded for marker in forbidden_paths), name
            return original(file, *args, **kwargs)

        return open_without_old_inputs

    monkeypatch.setattr(builtins, "open", guarded_open(builtins.open))
    monkeypatch.setattr(io, "open", guarded_open(io.open))
    assert not dataset.exists() and not derived.exists() and not figures.exists()
    assert cli.main(["prepare", "--study", str(dataset)]) == 0
    plan = read_plan(dataset / "plan.json")
    assert len(plan["tasks"]) == 1728 and plan["selection"]["architecture_smoke"] is True
    with HistoryStore(dataset, readonly=True) as store:
        assert store.complete_ids(plan) == set()
        assert len(store.documents.get("ehk-history-meta-v1", "fixture-r00")["nodes"]) == 64
    assert (
        cli.main(["run", "--study", str(dataset), "--micro-root", str(tmp_path / "unused-smp"), "--concurrency", "4"])
        == 0
    )
    assert len(generated) == len(set(generated)) == 1728
    assert cli.main(["analyze", "--study", str(dataset), "--output", str(derived)]) == 0
    assert cli.main(["plot", "--analysis", str(derived), "--output", str(figures)]) == 0
    receipt = json.loads((figures / "plot_receipt.json").read_bytes())
    assert receipt["schema"] == 2 and receipt["selected"] == "raw_means"
    assert "candidates" not in receipt and "default_candidate" not in receipt
    assert receipt["design"]["total_trajectories"] == 1728
    assert receipt["figure"]["grid"] == [2, 3] and receipt["figure"]["metric_panels"] == 5
    assert receipt["figure"]["legend_cell"] == [1, 2]
    assert not (figures / "candidates").exists()
    for suffix in (".pdf", ".png", "_caption.txt"):
        assert (figures / ("history_reposting" + suffix)).stat().st_size > 0


def verify_imported_measurements(source_campaign, dataset):
    """Compare all imported values with original JSON, not a derived CSV oracle."""
    source_campaign, dataset = Path(source_campaign), Path(dataset)
    plan = read_plan(dataset / "plan.json")
    expected = {}
    source_metadata = {}
    for policy, component in (
        ("StructureM9", source_campaign),
        ("OpinionM9", source_campaign / "algorithms" / "opinionm9"),
    ):
        study_path = component / "study.json"
        source_metadata[study_path] = sha(study_path)
        study = json.loads(study_path.read_bytes())
        for task in study["tasks"]:
            key = _coordinate(task, policy)
            assert key not in expected
            expected[key] = component / "runs" / task["id"]
    assert len(expected) == 1728
    assert {_coordinate(task) for task in plan["tasks"]} == set(expected)
    with HistoryStore(dataset, readonly=True) as store:
        assert store.complete_ids(plan) == {task["id"] for task in plan["tasks"]}
        for task in plan["tasks"]:
            folder = expected[_coordinate(task)]
            receipt_path = folder / "receipt.json"
            source_metadata[receipt_path] = sha(receipt_path)
            receipt = json.loads(receipt_path.read_bytes())
            measured = json.loads((folder / "measurements.json").read_bytes())
            actual = store.get(task, plan)
            assert actual["summary"] == measured["summary"], task["id"]
            for metric in METRICS:
                assert actual["summary"][metric] == measured["summary"][metric]
            indices = np.array(
                [[r["step"], r["ip"], r["is_index"], r["ih"]] for r in measured["trajectories"]], dtype=np.float64
            )
            degrees = np.array(
                [[r["node"], r["indegree"], r["outdegree"]] for r in measured["degrees"]], dtype=np.int64
            )
            np.testing.assert_array_equal(actual["indices"], indices)
            np.testing.assert_array_equal(actual["degrees"], degrees)
            assert actual["raw"]["format"] == "smp-history-jsonl-gzip-v1"
            assert actual["raw"]["sha256"] == receipt["files"]["history.jsonl.gz"]
    assert all(sha(path) == identity for path, identity in source_metadata.items())
    return {
        "source_runs": 1728,
        "exact_summary_and_array_matches": 1728,
        "source_metadata_unchanged": True,
        "native_runs_started": 0,
    }


@pytest.mark.skipif(
    not os.environ.get("EHK_HISTORY_ACCEPTANCE_SOURCE"), reason="explicit external corpus acceptance check"
)
def test_imported_real_pilot_matches_all_1728_original_measurements():
    result = verify_imported_measurements(
        os.environ["EHK_HISTORY_ACCEPTANCE_SOURCE"], os.environ["EHK_HISTORY_ACCEPTANCE_DATASET"]
    )
    assert result["exact_summary_and_array_matches"] == 1728


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-campaign", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(verify_imported_measurements(arguments.source_campaign, arguments.dataset), indent=2))
