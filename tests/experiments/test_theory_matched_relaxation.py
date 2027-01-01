"""Matched loss and eligibility experiments have independent, replayable arms."""

from collections import Counter, defaultdict
from itertools import product

import numpy as np
import pytest

from common.io.json import fingerprint
from common.io.records import write_record
from experiments.paper_theory.evidence.design import design, topics
from experiments.paper_theory.evidence.selection import ExperimentSelection
from experiments.paper_theory.evidence.task_scope import parse_task_scope
from theory.energy import interaction_matrix
from theory.recommendation import recommendation_kernel
from theory.rewiring import energy_rate, replacement_flux
from theory.runtime.completed import cached
from theory.runtime.population import population_request
from theory.runtime.relaxation import validate_relaxation
from theory.state import PairState, opinion_grid


def test_matched_relaxation_preserves_old_matched_tasks_and_records():
    old = design("matched")["tasks"]
    assert Counter(t["kind"] for t in old) == {"micro": 288, "pair": 36}
    assert fingerprint(old) == "6ff4ad28cd62e11ead3b09d3dac0524a21fe3d003f5162607579aae5bc51c497"
    for kind in ("micro", "pair"):
        payload = population_request(next(t for t in old if t["kind"] == kind), inspection={})
        assert "relaxation" not in payload and "micro_stopping" not in payload
        assert not payload["budgets"] and payload["request"]["record_every"] == 5
    assert {t["id"] for t in old}.isdisjoint(t["id"] for t in design("matched_relaxation")["tasks"])


@pytest.mark.parametrize(
    "profile,initials,branches,size",
    [("matched_relaxation", 4, 8, (500, 241, 33)), ("smoke_matched_relaxation", 2, 2, (60, 21, 3))],
)
def test_each_empirical_initial_has_all_branches_and_four_deterministic_pairs(profile, initials, branches, size):
    tasks = design(profile)["tasks"]
    assert topics(profile) == ("matched_relaxation",)
    assert len(tasks) == len({t["id"] for t in tasks}) == 4 * initials * (branches + 4)
    groups = defaultdict(list)
    for task in tasks:
        assert task["kind"] != "measure"
        p = task["parameters"]
        assert (p["population"], p["bins"], p["quadrature"]) == size
        assert p["epsilon"] == p["opinion_tolerance"] == 0.4
        assert task["initial_seed"] == 17000 + task["initial"]
        assert task["execution"] == task["kind"] + "_only"
        spec = {k: v for k, v in task.items() if k not in ("id", "roles")}
        assert task["id"] == task["kind"] + "_" + fingerprint(spec)[:20]
        groups[p["dynamics"], (p["recommender"], p["steepness"]), task["initial"]].append(task)
    assert set(groups) == set(product(("hk", "deffuant"), (("random", 1), ("opinion_random", 4)), range(initials)))
    for (_, _, initial), group in groups.items():
        micro = [t for t in group if t["kind"] == "micro"]
        pairs = [t for t in group if t["kind"] == "pair"]
        assert sorted(t["branch"] for t in micro) == list(range(branches))
        assert all(t["process_seed"] == 24000 + 100 * initial + t["branch"] for t in micro)
        assert all(t["branch"] == t["process_seed"] == 0 for t in pairs)
        assert {(t["parameters"].get("opinion_method", "measure"), t["relaxation"]["eligibility"]) for t in pairs} == {
            ("measure", "finite"),
            ("measure_moving", "finite"),
            ("measure_moving", "edge_stock"),
            ("measure_moving", "receiver"),
        }


def test_design_branch_filter_and_frozen_task_scope_keep_pair_identities():
    tasks = design("matched_relaxation")["tasks"]
    selection = ExperimentSelection(parts=("pair",), where={"initial": (1,), "branch": (6,)})
    pairs = design("matched_relaxation", selection=selection)["tasks"]
    assert len(pairs) == 16
    assert pairs == parse_task_scope(['kind="pair"', "initial=1"]).select(tasks)
    edge = parse_task_scope(['eligibility="edge_stock"', "initial=1"]).select(tasks)
    assert len(edge) == 4
    assert edge == [t for t in pairs if t["relaxation"]["eligibility"] == "edge_stock"]
    with pytest.raises(ValueError, match="fixed analysis horizon"):
        design("matched_relaxation", horizon=30.0)
    with pytest.raises(ValueError, match="matched_relaxation"):
        design("matched_relaxation", selection=ExperimentSelection(parameters={"opinion_method": "measure"}))


@pytest.mark.parametrize(
    "profile,end,short,detail,minimum,patience",
    [("matched_relaxation", 24000, 500, 1500, 6000, 2000), ("smoke_matched_relaxation", 200, 50, 100, 100, 20)],
)
def test_request_preserves_budgets_per_step_and_separate_stopping_rules(profile, end, short, detail, minimum, patience):
    selection = ExperimentSelection(where={"branch": (0,), "initial": (0,)})
    for task in design(profile, selection=selection)["tasks"]:
        assert task["kind"] != "measure"
        payload = population_request(task, inspection={})
        request = payload["request"]
        assert payload["relaxation"] == task["relaxation"] and payload["budgets"]
        assert "inspection" not in payload
        scalars = {k for k, v in request["observables"].items() if v is True and k != "endpoint_complement"}
        snapshots = {k for k, v in request["snapshots"].items() if v is True}
        assert scalars == {"node_energy", "edge_energy"}
        assert snapshots == {"rho", "edge"}
        assert request["record_every"] == 1
        moving = task["parameters"].get("opinion_method") == "measure_moving"
        assert request["confidence_mode"] == ("actual_support" if moving else "cell_average")
        mode = payload["relaxation"]["eligibility"]
        steps = end if mode in ("finite", "observed") else short
        assert request["steps"] == steps == max(payload["snapshot_steps"])
        assert {0, 1, short}.issubset(payload["snapshot_steps"])
        if task["kind"] == "micro":
            assert payload["relaxation"] == {"eligibility": "observed", "detail_steps": detail}
            assert payload["micro_stopping"] == {"mode": "ehk_natural", "minimum_steps": detail}
            assert detail in payload["snapshot_steps"]
        else:
            assert "micro_stopping" not in payload and payload["relaxation"]["detail_steps"] == 0
            stop = request["stopping"]
            if mode == "finite":
                assert stop["mode"] == "state_and_energy"
                assert (stop["minimum_steps"], stop["check_every"], stop["patience_steps"]) == (minimum, 10, patience)
            else:
                assert stop["mode"] == "fixed_steps"


@pytest.fixture(params=["measure", "measure_moving"])
def stopped_pair(request):
    task = next(
        t
        for t in design("smoke_matched_relaxation")["tasks"]
        if t["kind"] == "pair"
        and t["relaxation"]["eligibility"] == "finite"
        and t["parameters"].get("opinion_method", "measure") == request.param
    )
    rho = np.zeros(task["parameters"]["bins"])
    rho[len(rho) // 2] = 1
    state: dict[str, object] = {"rho": rho, "edge": task["parameters"]["degree"] * np.outer(rho, rho).ravel()}
    if request.param == "measure_moving":
        native = np.zeros(2 * len(rho))
        native[::2] = rho
        state = {
            "positions": np.repeat(opinion_grid(len(rho)), 2),
            "rho": native,
            "edge": task["parameters"]["degree"] * np.outer(native, native).ravel(),
            "projected_rho": rho,
            "projected_edge": state["edge"],
            "moving_ledger": {"eligible_fraction": 0.0},
        }
    frames = [
        {
            "step": i,
            "time": float(i),
            "node_energy": 0.0,
            "edge_energy": 0.0,
            "budget_rewire": 0.0,
            "budget_motion": 0.0,
            "eligible_fraction": 0.0,
            **state,
        }
        for i in range(121)
    ]
    diag = {
        "converged": True,
        "stop_reason": "converged_state_and_energy",
        "executed_steps": 120,
        "stable_steps": 20,
        "max_node_mass_residual": 0.0,
        "max_fixed_degree_residual": 0.0,
    }
    result = {"initial_hash": "fixture", "pair": {"frames": frames, "diagnostics": diag}}
    return task, result


def test_pair_cache_accepts_verified_early_stop_and_rejects_damaged_step_data(tmp_path, stopped_pair):
    task, result = stopped_pair
    frames, diag = result["pair"]["frames"], result["pair"]["diagnostics"]
    assert validate_relaxation(task, result) == 120
    path = tmp_path / "pair.msgpack.lz4"
    write_record(path, task, result)
    assert cached(path, task, "pair")
    for target, key, bad in (
        (diag, "stable_steps", 19),
        (diag, "stable_steps", 21),
        (diag, "stable_steps", 30),
        (frames[0], "eligible_fraction", 0.5),
        (frames[12], "step", 11),
        (frames[7], "budget_motion", 0.01),
        (frames[1], "eligible_fraction", 1.1),
        (frames[-1], "edge", []),
    ):
        previous, target[key] = target[key], bad
        write_record(path, task, result)
        assert not cached(path, task, "pair")
        target[key] = previous


@pytest.mark.parametrize("end", [100, 109, 110, 111])
def test_pair_stop_requires_complete_patience_intervals_on_check_schedule(stopped_pair, end):
    task, result = stopped_pair
    pair = result["pair"]
    pair["frames"] = pair["frames"][: end + 1]
    pair["diagnostics"]["executed_steps"] = end
    # With minimum=100, interval=10 and patience=20 the first two credits are at 100 and 110.
    if end == 110:
        assert validate_relaxation(task, result) == end
    else:
        with pytest.raises(ValueError, match="pair stop"):
            validate_relaxation(task, result)


@pytest.fixture
def stopped_micro():
    task = next(t for t in design("smoke_matched_relaxation")["tasks"] if t["kind"] == "micro")
    p = task["parameters"]
    n, bins, degree = p["population"], p["bins"], p["degree"]
    rho = np.zeros(bins)
    rho[bins // 2] = 1
    state = {
        "rho": rho,
        "edge": degree * np.outer(rho, rho).ravel(),
        "microscopic_opinions": np.zeros(n),
        "microscopic_targets": ((np.arange(n)[:, None] + np.arange(1, degree + 1)) % n).ravel(),
    }
    frames = [
        {
            "step": i,
            "time": float(i),
            "exact_node_energy": 0.0,
            "rewires": 0,
            "exact_edge_energy": 0.0,
            "budget_rewire": 0.0,
            "budget_motion": 0.0,
            **state,
        }
        for i in range(121)
    ]
    columns = {k: np.zeros(120) for k in ("eligible", "positive_j", "positive_v", "list_expected", "max_displacement")}
    columns["positive_v"][:] = n
    columns["max_displacement"][:59] = 1e-6
    columns["stable_steps"] = np.maximum(0, np.arange(1, 121) - 59)
    columns["j_histogram"] = np.zeros(120 * (degree + 1))
    columns["j_histogram"][:: degree + 1] = n
    for key in ("count", "sum_j", "sum_j2", "eligible", "positive_j", "positive_v", "list_expected"):
        columns["cell_" + key] = np.zeros(100 * bins)
    columns["cell_count"][bins // 2 :: bins] = n
    columns["cell_positive_v"][bins // 2 :: bins] = n
    result = {
        "frames": frames,
        "relaxation": columns,
        "stopping": {
            "mode": "ehk_natural",
            "max_steps": 200,
            "executed_steps": 120,
            "stable_steps": 61,
            "stop_reason": "halt",
        },
    }
    return task, result


def test_micro_list_histogram_covers_execution_and_cell_observations_cover_detail_window(stopped_micro):
    task, result = stopped_micro
    columns = result["relaxation"]
    assert validate_relaxation(task, result) == 120
    for key in ("eligible", "cell_positive_v", "cell_list_expected", "j_histogram"):
        broken = {**columns, key: columns[key][:-1]}
        with pytest.raises(ValueError, match=key):
            validate_relaxation(task, {**result, "relaxation": broken})


@pytest.mark.parametrize(
    "column,index",
    [
        ("eligible", -1),
        ("j_histogram", -1),
        ("cell_positive_j", 1),
        ("cell_sum_j2", 1),
        ("cell_list_expected", 3),
        ("stable_steps", 73),
    ],
)
def test_micro_cache_rejects_inconsistent_counts_even_with_complete_columns(stopped_micro, tmp_path, column, index):
    task, result = stopped_micro
    path = tmp_path / "micro.msgpack.lz4"
    write_record(path, task, result)
    assert cached(path, task, "micro")
    result["relaxation"][column][index] += 1
    write_record(path, task, result)
    assert not cached(path, task, "micro")


@pytest.mark.parametrize("rewires", [None, -1, 1, 0.5])
def test_micro_rewires_must_be_recorded_and_bounded_by_eligibility(stopped_micro, rewires):
    task, result = stopped_micro
    last = result["frames"][-1]
    if rewires is None:
        last.pop("rewires")
    else:
        last["rewires"] = rewires
    with pytest.raises(ValueError, match="rewires"):
        validate_relaxation(task, result)


def test_micro_halt_waits_for_detail_and_then_stops_at_first_native_signal(stopped_micro):
    task, result = stopped_micro
    result["relaxation"]["stable_steps"] = np.arange(1, 121)
    result["relaxation"]["max_displacement"][:] = 0
    result["stopping"]["stable_steps"] = 120
    with pytest.raises(ValueError, match="first natural stop"):
        validate_relaxation(task, result)
    result["frames"] = result["frames"][:101]
    result["stopping"].update(executed_steps=100, stable_steps=100)
    for key, values in result["relaxation"].items():
        if not key.startswith("cell_"):
            width = task["parameters"]["degree"] + 1 if key == "j_histogram" else 1
            result["relaxation"][key] = values[: 100 * width]
    assert validate_relaxation(task, result) == 100


def test_only_cell_averaged_confidence_allows_positive_signed_replacement(stopped_pair, stopped_micro):
    # On B=21, epsilon=.4 spans 4.2 cell widths. Integrating the hard cutoff
    # over a pair of cells gives partial compatibility at offsets 4 and 5.
    bins, degree = 21, 15
    rho = np.zeros(bins)
    rho[[0, 4, 5]] = 0.001, 0.001, 0.998
    edge = np.diag(degree * rho)
    edge[0, 0], edge[0, 4] = 0, degree * rho[0]
    state = PairState(rho, edge, degree)
    axis = opinion_grid(bins)
    offsets = np.abs(np.subtract.outer(np.arange(bins), np.arange(bins)))
    confidence = np.select([offsets < 4, offsets == 4, offsets == 5], [1, 0.68, 0.02])
    flux = replacement_flux(state, recommendation_kernel(state, axis), confidence, 10)
    change = energy_rate(flux, interaction_matrix(axis, 0.4), degree, 0.04)
    assert change > 1e-10
    for task, result in (stopped_pair, stopped_micro):
        frames = result["frames"] if task["kind"] == "micro" else result["pair"]["frames"]
        for frame in frames[1:]:
            frame.update(budget_rewire=change, budget_motion=-change)
        if task["kind"] == "pair" and task["parameters"].get("opinion_method", "measure") == "measure":
            assert validate_relaxation(task, result) == 120
        else:
            with pytest.raises(ValueError, match="energy budget"):
                validate_relaxation(task, result)
