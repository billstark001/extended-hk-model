"""Portable task views retain source identities and honest missing coverage."""

import json
from copy import deepcopy
from dataclasses import asdict

import pytest

from common.experiments.plans import coverage, freeze_plan
from common.io.json import atomic_json, fingerprint, sha
from common.runtime.failures import ProtocolError
from experiments.paper_theory.evidence.bundle import Bundle, export_raw
from experiments.paper_theory.evidence.composition import compose_sources
from experiments.paper_theory.evidence.design import design
from tests.experiments.test_theory_named_tasks import synthetic_records
from theory.parameters import Parameters


def make_source(root, *, confidence_matched=False):
    tasks = []
    for epsilon in (0.2, 0.4, 0.8):
        parameters = asdict(Parameters(
            bins=3, alpha=0.5, dt=1.0, horizon=1.0, degree=1.0, population=3,
            ratio=1.0, epsilon=epsilon, opinion_tolerance=epsilon if confidence_matched else 0.4,
        ))
        task = {"kind": "measure", "parameters": parameters, "roles": ["scaling"]}
        task["id"] = "measure_" + fingerprint(task)[:20]
        tasks.append(task)
    candidate = design("smoke_scaling")
    candidate["tasks"] = tasks
    candidate["analysis_protocol"]["opinion_tolerance_policy"] = "match_epsilon" if confidence_matched else "fixed"
    plan = freeze_plan(root / "plan.json", candidate)
    synthetic_records(root, plan)
    return plan


def test_subset_preserves_original_tasks_bindings_and_missing_coverage(tmp_path):
    source, output = tmp_path / "source", tmp_path / "view"
    plan = make_source(source)
    first, missing, excluded = plan["tasks"]
    (source / "measure" / "raw" / (missing["id"] + ".npz")).unlink()
    (source / "measure" / "raw" / (excluded["id"] + ".npz")).write_bytes(b"excluded corrupt raw is never read")
    originals = {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()}

    export_raw(source, output, task_ids=[missing["id"], first["id"]])
    bundle = Bundle(output)
    assert bundle.plan["tasks"] == [first, missing]
    assert bundle.plan["task_subset"] == {"source_plan": plan, "task_ids": [first["id"], missing["id"]]}
    assert bundle.manifest["task_subset"] == {
        "source_plan_fingerprint": plan["plan_fingerprint"], "task_ids": [first["id"], missing["id"]],
    }
    assert coverage(bundle.plan["tasks"], bundle.manifest["records"]) == {
        "planned": 2, "completed": 1, "missing": [missing["id"]],
    }
    assert bundle.manifest["bindings"]["measure"] == json.loads((source / "measure" / "binding.json").read_text())
    assert bundle.manifest["provenance"] == [{
        "id": first["id"], "kind": "measure",
        "path": str(source / "measure" / "raw" / (first["id"] + ".npz")),
        "sha256": sha(source / "measure" / "raw" / (first["id"] + ".npz")),
    }]
    assert {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()} == originals

    # A portable view needs neither the original source path nor its raw records.
    bundle.close()
    source.rename(tmp_path / "offline")
    output.rename(tmp_path / "relocated")
    relocated = Bundle(tmp_path / "relocated")
    assert relocated.case(first)["final_rho"].shape == (3,)


@pytest.mark.parametrize("selection", [[], ["unknown"], ["repeat", "repeat"], [None]])
def test_invalid_explicit_subset_is_rejected_before_writing_output(tmp_path, selection):
    source, output = tmp_path / "source", tmp_path / "view"
    make_source(source)
    with pytest.raises(ValueError):
        export_raw(source, output, task_ids=selection)
    assert not output.exists()


def test_an_existing_view_cannot_silently_change_its_selected_tasks(tmp_path):
    source, output = tmp_path / "source", tmp_path / "view"
    plan = make_source(source)
    identifier = plan["tasks"][0]["id"]
    export_raw(source, output, task_ids=[identifier])
    export_raw(source, output, task_ids=[identifier])
    assert Bundle(output).manifest["reused_records"] == 1
    with pytest.raises(ProtocolError, match="experiment plan changed"):
        export_raw(source, output, task_ids=[plan["tasks"][1]["id"]])
    with Bundle(output) as bundle:
        assert list(bundle.tasks) == [identifier]


def test_embedded_source_and_subset_membership_are_authenticated(tmp_path):
    source, output = tmp_path / "source", tmp_path / "view"
    plan = make_source(source)
    export_raw(source, output, task_ids=[plan["tasks"][0]["id"]])
    candidate = deepcopy(Bundle(output).plan)
    candidate["task_subset"]["source_plan"]["profile"] = "changed"
    # Even a newly hashed view cannot legitimize a changed source plan.
    candidate.pop("plan_fingerprint")
    atomic_json(output / "plan.json", {**candidate, "plan_fingerprint": fingerprint(candidate)})
    with pytest.raises(ProtocolError, match="source plan content/hash mismatch"):
        Bundle(output)


def test_subset_tasks_cannot_rewrite_source_parameters_even_with_a_new_view_hash(tmp_path):
    source, output = tmp_path / "source", tmp_path / "view"
    plan = make_source(source)
    export_raw(source, output, task_ids=[plan["tasks"][0]["id"]])
    candidate = deepcopy(Bundle(output).plan)
    candidate["tasks"][0]["parameters"]["opinion_tolerance"] = 0.9
    candidate.pop("plan_fingerprint")
    atomic_json(output / "plan.json", {**candidate, "plan_fingerprint": fingerprint(candidate)})
    with pytest.raises(ProtocolError, match="differs from its declared source tasks"):
        Bundle(output)


def test_old_confidence_slice_and_new_scientific_plan_compose_without_old_tasks(tmp_path):
    old, new, view, output = (tmp_path / name for name in ("old", "new", "old-view", "combined"))
    old_plan = make_source(old)
    new_plan = make_source(new, confidence_matched=True)
    middle = old_plan["tasks"][1]
    export_raw(old, view, task_ids=[middle["id"]])
    new_selected = [task for task in new_plan["tasks"] if task["parameters"]["epsilon"] != 0.4]
    # A separate new frozen batch records the design actually assigned to it.
    (new / "plan.json").unlink()
    freeze_plan(new / "plan.json", {**new_plan, "tasks": new_selected})
    compose_sources([str(view), str(new)], output)
    bundle = Bundle(output)
    assert coverage(bundle.plan["tasks"], bundle.manifest["records"])["completed"] == 3
    assert set(bundle.tasks) == {middle["id"], *(task["id"] for task in new_selected)}
    assert all(task["parameters"]["epsilon"] == task["parameters"]["opinion_tolerance"] for task in bundle.tasks.values())
    composition = json.loads((output / "composition.json").read_text())
    old_descriptor = next(item for item in composition["sources"] if item["plan"].get("task_subset"))
    assert old_descriptor["plan"]["task_subset"]["source_plan"] == old_plan
