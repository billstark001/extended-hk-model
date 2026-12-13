"""The pure-micro population plan is complete and has a physical time cap."""

from collections import Counter

import pytest

from common.io.json import fingerprint
from experiments.paper_theory import __main__ as cli
from experiments.paper_theory.evidence.design import PROFILES, design, topics
from experiments.paper_theory.evidence.manuscript_design import DESIGN_FINGERPRINT
from experiments.paper_theory.evidence.selection import ExperimentSelection


def test_population_micro_full_matrix_is_independent_of_the_old_population_design():
    plan = design("population_micro")
    tasks = plan["tasks"]
    assert "population_micro" in PROFILES
    assert topics("population_micro") == ("population",)
    assert Counter(task["kind"] for task in tasks) == {"micro": 1440}
    conditions = Counter(
        (task["parameters"]["dynamics"], task["parameters"]["epsilon"],
         task["parameters"]["recommender"], task["parameters"]["steepness"],
         task["parameters"]["population"])
        for task in tasks
    )
    assert len(conditions) == 90 and set(conditions.values()) == {16}
    assert {key[-1] for key in conditions} == {250, 500, 1000, 2000, 4000}
    assert {(key[2], key[3]) for key in conditions} == {
        ("random", 1), ("opinion_random", 4), ("structure_random_l0", 4),
    }
    assert all(task["execution"] == "micro_only" for task in tasks)
    assert all(task["micro_stopping"] == {"mode": "ehk_natural"} for task in tasks)
    assert all(task["parameters"]["horizon"] / task["parameters"]["alpha"] == 20_000 for task in tasks)
    assert all(task["initial_seed"] == 17000 + task["initial"] for task in tasks)
    assert all(task["process_seed"] == 24000 + 100 * task["initial"] + task["branch"] for task in tasks)
    assert len({task["id"] for task in tasks}) == len(tasks)
    assert Counter(task["kind"] for task in design("population")["tasks"]) == {"micro": 768, "pair": 192}
    assert fingerprint(design("manuscript_20261012")) == DESIGN_FINGERPRINT


def test_population_micro_public_cli_can_freeze_and_filter_a_full_design(tmp_path):
    plan = cli.main(["plan", "--profile", "population_micro", "--where", "epsilon=0.4",
                     "--work-dir", str(tmp_path)])
    assert len(plan["tasks"]) == 480
    directory = tmp_path / "evidence" / "population_micro"
    assert (directory / "micro" / "design.json").is_file()
    assert not (directory / "pair").exists()
    assert not (directory / "measure").exists()
    assert all(task["parameters"]["epsilon"] == 0.4 for task in plan["tasks"])
    assert plan["analysis_protocol"]["population_horizon_tau"] == 400
    assert plan["analysis_protocol"]["population_max_steps"] == 20_000


def test_population_micro_keeps_the_round_cap_after_alpha_replacement():
    selection = ExperimentSelection(parameters={"alpha": 0.04}, where={"epsilon": (0.4,)})
    plan = design("population_micro", selection=selection)
    assert len(plan["tasks"]) == 480
    assert {task["parameters"]["horizon"] for task in plan["tasks"]} == {800}
    assert all(task["micro_stopping"]["mode"] == "ehk_natural" for task in plan["tasks"])
    assert plan["selection"] == selection.to_dict()
    for task in plan["tasks"]:
        spec = {name: value for name, value in task.items() if name not in ("id", "roles")}
        assert task["id"] == "micro_" + fingerprint(spec)[:20]


def test_population_micro_allows_short_validation_but_rejects_excessive_caps():
    plan = design("population_micro", horizon=0.08,
                  selection=ExperimentSelection(where={"epsilon": (0.4,), "population": (250,),
                                                        "initial": (0,), "branch": (0,)}))
    assert len(plan["tasks"]) == 6
    assert {task["parameters"]["horizon"] for task in plan["tasks"]} == {0.08}
    with pytest.raises(ValueError, match="20000"):
        design("population_micro", horizon=400.02)
    with pytest.raises(ValueError, match="20000"):
        design("population_micro", selection=ExperimentSelection(parameters={"alpha": 0.01, "horizon": 201}))
    with pytest.raises(ValueError, match="no experiment tasks"):
        design("population_micro", selection=ExperimentSelection(parts=("pair",)))


@pytest.mark.parametrize("parameters", [
    {"bins": 241}, {"quadrature": 9}, {"opinion_method": "measure_moving"},
    {"moving_representation_version": "moving_moment_hull_v1"},
])
def test_population_micro_rejects_numerical_replacements_that_cannot_apply_to_micro(parameters):
    with pytest.raises(ValueError, match="no mesoscopic part"):
        design("population_micro", selection=ExperimentSelection(parameters=parameters))
