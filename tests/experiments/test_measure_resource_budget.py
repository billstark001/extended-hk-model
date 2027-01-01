"""Explicit solver resource limits preserve scientific pairing coordinates."""

from copy import deepcopy

import numpy as np
import pytest

from common.experiments.plans import freeze_plan, read_plan
from common.io.json import fingerprint
from experiments.paper_theory.__main__ import main
from experiments.paper_theory.evidence.bundle import Bundle
from experiments.paper_theory.evidence.composition import compose_sources
from tests.experiments.test_theory_composition import source
from tests.experiments.test_theory_named_tasks import synthetic_records
from theory.parameters import Parameters
from theory.runtime.measure import measure_request
from theory.runtime.population import population_request

BUDGET = "max_request_working_set_bytes"


@pytest.mark.parametrize("method", ["measure", "measure_moving"])
def test_explicit_budget_is_the_only_added_payload_field_and_none_preserves_default(method):
    parameters = Parameters(bins=9, quadrature=3, horizon=.04, opinion_method=method)
    original = measure_request("resource-policy", parameters)
    assert BUDGET not in original
    assert measure_request("resource-policy", parameters, max_request_working_set_bytes=None) == original
    assert measure_request("resource-policy", parameters, max_request_working_set_bytes=1 << 30) == {
        **original, BUDGET: 1 << 30,
    }


@pytest.mark.parametrize("value", [0, -1, True, False, 1.0, "1073741824", np.int64(1), [], {}])
def test_working_set_limit_requires_a_positive_builtin_integer(value):
    with pytest.raises(ValueError, match="max_request_working_set_bytes must be a positive integer"):
        measure_request("invalid-resource-policy", Parameters(), max_request_working_set_bytes=value)


@pytest.mark.parametrize("kind", ["micro", "pair"])
def test_population_adapter_preserves_the_explicit_nested_solver_budget(kind):
    task = {
        "id": "population-resource-policy", "kind": kind,
        "execution": "micro_only" if kind == "micro" else "pair_only",
        "parameters": Parameters(bins=9, quadrature=3, horizon=.04, opinion_method="measure_moving").to_dict(),
        "request_options": {BUDGET: 1 << 30}, "initial": 0, "initial_seed": 17,
        "branch": 0, "process_seed": 24, "selection": "weighted", "roles": ["matched"],
    }
    before = deepcopy(task)
    assert population_request(task, inspection={})["request"][BUDGET] == 1 << 30
    assert task == before


def test_cli_request_selection_accepts_an_explicit_working_set_budget(tmp_path):
    plan = main(["plan", "--profile", "smoke_numerics", "--part", "measure", "--request",
                 f"{BUDGET}=1073741824", "--work-dir", str(tmp_path)])
    assert plan["tasks"]
    assert all(task["request_options"][BUDGET] == 1 << 30 for task in plan["tasks"])


def test_resource_only_difference_does_not_break_pairing_or_rewrite_saved_tasks(tmp_path):
    microscopic, _ = source(tmp_path, "microscopic", ["micro"])
    original_pair, original_tasks = source(tmp_path, "original_prediction", ["pair"])
    task = deepcopy(original_tasks[0])
    task["request_options"][BUDGET] = 1 << 30
    task["id"] = "pair_" + fingerprint({key: value for key, value in task.items() if key not in ("id", "roles")})[:20]
    assert task["id"] != original_tasks[0]["id"]
    budgeted_pair = tmp_path / "budgeted_prediction"
    plan = {**read_plan(original_pair / "plan.json"), "tasks": [task]}
    freeze_plan(budgeted_pair / "plan.json", plan)
    synthetic_records(budgeted_pair, plan)
    output = compose_sources([f"micro={microscopic}", f"pair={budgeted_pair}"], tmp_path / "combined")
    bundle = Bundle(output)
    comparisons = [view for view in bundle.analysis_tasks().values() if view.get("comparison")]
    assert len(comparisons) == 1
    assert comparisons[0]["pair_id"] == task["id"]
    assert bundle.tasks[task["id"]] == task
    assert bundle.tasks[task["id"]]["request_options"][BUDGET] == 1 << 30
    assert BUDGET not in original_tasks[0]["request_options"]

@pytest.mark.parametrize("method", ["measure", "measure_moving"])
def test_observations_are_opt_in_and_times_do_not_select_arrays(method):
    p = Parameters(opinion_method=method)
    raw = measure_request("empty", p, snapshot_taus=[0, 1])
    assert raw["snapshots"]["record_steps"] == []
    assert not any(raw["snapshots"].values())
    assert {k for k, flag in raw["observables"].items() if flag is True} == {"endpoint_complement"}
    raw = measure_request(
        "selected", p, observable_fields=("edge_energy",), snapshot_fields=("velocity",),
        final_snapshot_fields=("rho",),
    )
    assert {k for k, flag in raw["observables"].items() if flag is True} == {"endpoint_complement", "edge_energy"}
    assert {k for k, flag in raw["snapshots"].items() if flag is True} == {"velocity", "final_rho"}
    assert raw["snapshots"]["record_steps"] == [0, 1]


@pytest.mark.parametrize("key, value", [
    ("observable_fields", ["polarisation"]), ("observable_fields", "edge_energy"),
    ("observable_fields", ["endpoint_complement"]), ("snapshot_fields", ["final_rho"]),
    ("final_snapshot_fields", ["velocity"]),
])
def test_invalid_collection_is_rejected(key, value):
    with pytest.raises(ValueError, match=key):
        measure_request("invalid", Parameters(), **{key: value})

@pytest.mark.parametrize("field", ["polarization", "subjective", "pathway", "polarization_first_passage"])
def test_distance_estimator_is_explicit_only_when_consumed(field):
    p = Parameters(opinion_method="measure_moving")
    key = "distance_kde_subdivisions"
    assert key not in measure_request("energy", p, observable_fields=("node_energy",))["resolution"]
    assert measure_request("fft", p, observable_fields=(field,))["resolution"][key] == 8
    assert measure_request("direct", p, observable_fields=(field,), distance_kde_subdivisions=0)["resolution"][key] == 0
    for invalid in (-1, 0.5, True):
        with pytest.raises(ValueError, match=key):
            measure_request("invalid", p, observable_fields=(field,), distance_kde_subdivisions=invalid)
