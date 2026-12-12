"""Operational subsets preserve frozen identities and the existing authenticated cache."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from common.experiments.execution import TaskAdapter
from common.experiments.plans import freeze_plan
from common.io.json import atomic_json, sha
from experiments.paper_theory.evidence.task_scope import TaskScope, parse_task_scope


def tasks():
    return [
        {"id": "cached", "kind": "measure", "parameters": {"epsilon": .4, "recommender": "random"}},
        {"id": "pending", "kind": "measure", "parameters": {"epsilon": .4, "recommender": "opinion_random"}},
        {"id": "unneeded", "kind": "measure", "parameters": {"epsilon": .2, "recommender": "random"}},
        {"id": "micro", "kind": "micro", "parameters": {"epsilon": .4, "recommender": "random"}},
    ]


def test_coordinate_unions_intersect_without_rewriting_frozen_tasks():
    original = tasks()
    before = deepcopy(original)
    scope = parse_task_scope([
        "epsilon=0.4", 'kind="measure"', 'recommender="random"', 'recommender="opinion_random"',
    ])
    chosen = scope.select(original)
    assert chosen == original[:2]
    assert chosen[0] is original[0] and chosen[1] is original[1]
    assert original == before
    assert scope.to_dict()["where"]["recommender"] == ["random", "opinion_random"]


def test_id_file_selection_preserves_plan_order_and_validates_every_requested_id():
    original = tasks()
    scope = parse_task_scope(["epsilon=0.4"], ["pending", "cached", "unneeded"])
    assert [item["id"] for item in scope.select(original)] == ["cached", "pending"]
    assert scope.to_dict()["task_ids"] == ["pending", "cached", "unneeded"]
    with pytest.raises(ValueError, match="unknown frozen task IDs: absent"):
        parse_task_scope(["epsilon=0.4"], ["cached", "absent"]).select(original)
    with pytest.raises(ValueError, match="unknown frozen task IDs"):
        parse_task_scope(['id="cached"', 'id="absent"']).select(original)


def test_omitted_solver_defaults_match_without_rewriting_legacy_parameters():
    from theory.parameters import Parameters

    fixed = {
        "id": "fixed", "kind": "measure",
        "parameters": {**Parameters().to_dict(), "historical_extra": "retained"},
    }
    moving = {
        "id": "moving", "kind": "measure",
        "parameters": Parameters(opinion_method="measure_moving").to_dict(),
    }
    original = [fixed, moving]
    before = deepcopy(original)
    assert "opinion_method" not in fixed["parameters"]
    assert parse_task_scope(['opinion_method="measure"']).select(original) == [fixed]
    assert parse_task_scope(['opinion_method="measure_moving"']).select(original) == [moving]
    assert original == before
    assert parse_task_scope(['opinion_method="measure"']).select(original)[0] is fixed


@pytest.mark.parametrize("where,ids", [
    (["unknown=1"], None), (["epsilon=true"], None), (["epsilon=NaN"], None),
    (["epsilon=[0.4]"], None), ([], []), ([], ["cached", "cached"]), ([], [3]),
])
def test_scope_rejects_invalid_selectors(where, ids):
    with pytest.raises(ValueError):
        parse_task_scope(where, ids)


def test_no_matching_tasks_fail_instead_of_completing_an_empty_scope():
    with pytest.raises(ValueError, match="selects no frozen tasks"):
        parse_task_scope(["epsilon=0.9"]).select(tasks())


def test_receipt_records_all_wanted_tasks_including_unfinished_records(tmp_path):
    frozen = freeze_plan(tmp_path / "plan.json", {"profile": "main", "tasks": tasks()})
    scope = parse_task_scope(["epsilon=0.4", 'kind="measure"'])
    receipt = scope.receipt(frozen)
    assert receipt["source_plan_fingerprint"] == frozen["plan_fingerprint"]
    assert receipt["source_planned"] == 4
    assert receipt["selected_planned"] == 2
    assert receipt["task_ids"] == ["cached", "pending"]


def test_study_executes_only_subset_and_keeps_original_cache_and_plan(tmp_path, monkeypatch):
    from experiments.paper_theory import study

    directory = tmp_path / "evidence" / "main"
    frozen = freeze_plan(directory / "plan.json", {"profile": "main", "tasks": tasks()})
    original = (directory / "plan.json").read_bytes()
    engine = tmp_path / "fixture-engine"
    engine.write_bytes(b"fixture executable, never launched")
    atomic_json(tmp_path / "build" / "manifest.json", {"binary": str(engine), "binary_sha256": sha(engine)})
    completed = {"cached"}
    computed = []

    def adapter(*args, **kwargs):
        def compute(task):
            computed.append(task["id"])
            return task["id"]

        def save(task, result):
            completed.add(result)

        return TaskAdapter(lambda task: task["id"], lambda task: task["id"] in completed, compute, save)

    monkeypatch.setattr(study, "MeasureAdapter", adapter)
    monkeypatch.setattr(study, "PopulationAdapter", lambda *args, **kwargs: pytest.fail("unselected micro adapter"))
    options = SimpleNamespace(
        profile="main", horizon=None, resume=True, concurrency=1, force=False, limit=None, binary=None,
        task_scope=parse_task_scope(["epsilon=0.4", 'kind="measure"']),
    )
    owner = study.TheoryStudy(options, tmp_path, tmp_path / "build", tmp_path, tmp_path)
    owner.run()
    owner.run()
    assert computed == ["pending"]
    assert completed == {"cached", "pending"}
    assert (directory / "plan.json").read_bytes() == original
    assert json.loads((directory / "measure" / "design.json").read_text())["tasks"] == frozen["tasks"][:3]


@pytest.mark.parametrize("action", ["run", "resume"])
def test_cli_keeps_operational_scope_separate_from_scientific_selection(tmp_path, monkeypatch, action):
    from experiments.paper_theory import __main__ as cli
    from experiments.paper_theory import run

    ids = tmp_path / "ids.json"
    ids.write_text('["cached", "pending"]')
    seen = []
    monkeypatch.setattr(run, "launch", lambda args: seen.append(args))
    cli.main([
        action, "--run-dir" if action == "resume" else "--work-dir", str(tmp_path / "bulk"),
        "--publish-dir", str(tmp_path / "publish"), "--task-where", "epsilon=0.4",
        "--task-ids-file", str(ids), "--phase", "run",
    ])
    assert len(seen) == 1
    assert seen[0].selection is None
    assert seen[0].task_scope == TaskScope({"epsilon": (.4,)}, ("cached", "pending"))


@pytest.mark.parametrize("arguments", [
    ["plan"], ["status"], ["analyze"], ["run"], ["resume", "--phase", "run", "--phase", "analyze"],
])
def test_cli_rejects_scope_for_other_phases_before_writing_outputs(tmp_path, arguments):
    from experiments.paper_theory.__main__ import main

    with pytest.raises(SystemExit) as error:
        main([*arguments, "--task-where", "epsilon=0.4", "--work-dir", str(tmp_path / "absent")])
    assert error.value.code == 2
    assert not (tmp_path / "absent").exists()


def test_cli_export_selects_wanted_tasks_before_reading_records(tmp_path, monkeypatch):
    from experiments.paper_theory import __main__ as cli
    from experiments.paper_theory.evidence import bundle

    freeze_plan(tmp_path / "source" / "plan.json", {"profile": "main", "tasks": tasks()})
    seen = []
    monkeypatch.setattr(bundle, "export_raw", lambda *args, **kwargs: seen.append((args, kwargs)))
    cli.main([
        "export", "--run-dir", str(tmp_path / "source"), "--output-dir", str(tmp_path / "view"),
        "--task-where", "epsilon=0.4", "--task-where", 'kind="measure"',
    ])
    assert seen == [((tmp_path / "source", tmp_path / "view"), {"force": False, "task_ids": ["cached", "pending"]})]
