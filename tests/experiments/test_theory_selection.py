"""Independent experiment parts retain physical identities across solver runs."""

from collections import Counter

import pytest

from common.io.json import fingerprint
from experiments.paper_theory.evidence.design import design
from experiments.paper_theory.evidence.manuscript_design import DESIGN_FINGERPRINT, SMOKE_DESIGN_FINGERPRINT
from experiments.paper_theory.evidence.selection import ExperimentSelection, parse_selection


def test_solver_replacements_reuse_micro_trajectories_and_change_only_mesoscopic_tasks():
    old = design("main_smoke")
    chosen = ExperimentSelection(parameters={"opinion_method": "measure_moving", "bins": 41, "quadrature": 5})
    new = design("main_smoke", selection=chosen)
    assert [t for t in old["tasks"] if t["kind"] == "micro"] == [t for t in new["tasks"] if t["kind"] == "micro"]
    assert {t["id"] for t in old["tasks"] if t["kind"] == "pair"}.isdisjoint(
        {t["id"] for t in new["tasks"] if t["kind"] == "pair"}
    )
    assert all(t["parameters"]["opinion_method"] == "measure_moving" for t in new["tasks"] if t["kind"] != "micro")
    assert new["analysis_protocol"]["numerical_baseline"]["bins"] == 41
    assert new["analysis_protocol"]["matched_bins"] == 41
    assert new["selection"] == chosen.to_dict()


def test_pair_part_deduplicates_process_branches_and_micro_runs_independently():
    full = design("smoke_matched")
    assert Counter(t["kind"] for t in full["tasks"]) == {"micro": 24, "pair": 12}
    first = design("smoke_matched", selection=ExperimentSelection(parts=("pair",), where={"branch": (0,)}))
    second = design("smoke_matched", selection=ExperimentSelection(parts=("pair",), where={"branch": (1,)}))
    assert first["tasks"] == second["tasks"]
    micro = design("smoke_matched", selection=ExperimentSelection(parts=("micro",)))
    assert {t["execution"] for t in micro["tasks"]} == {"micro_only"}
    assert {t["execution"] for t in first["tasks"]} == {"pair_only"}


def test_physical_replacements_and_observation_times_apply_to_each_part():
    selection = ExperimentSelection(
        parameters={"horizon": .08, "epsilon": .3},
        request_options={"snapshot_taus": [0, .04, .08], "stopping": None},
    )
    plan = design("main_smoke", selection=selection)
    assert {t["kind"] for t in plan["tasks"]} == {"measure", "micro", "pair"}
    assert all(t["parameters"]["horizon"] == .08 for t in plan["tasks"])
    assert all(t["parameters"]["opinion_tolerance"] == .3 for t in plan["tasks"])
    assert all(t["request_options"]["snapshot_taus"] == [0, .04, .08] for t in plan["tasks"])
    assert all("stopping" not in t["request_options"] for t in plan["tasks"])
    assert plan["analysis_protocol"]["maximum_horizon_tau"] == .08
    assert plan["analysis_protocol"]["confidence_radii"] == [.3]
    assert plan["analysis_protocol"]["opinion_tolerance_policy"] == "match_epsilon"
    assert plan["analysis_protocol"]["main_snapshot_tau"] <= .08
    measure = design("smoke_scaling", selection=ExperimentSelection(parts=("measure",), parameters={"dt": .5}))
    assert all(t["parameters"]["dt"] == .5 for t in measure["tasks"])
    with pytest.raises(ValueError, match="require dt=1"):
        design("smoke_matched", selection=ExperimentSelection(parameters={"dt": .5}))


def test_explicit_recommendation_support_keeps_an_independent_platform_policy():
    plan = design(
        "main_smoke",
        selection=ExperimentSelection(parameters={"epsilon": .3, "opinion_tolerance": .4}),
    )
    assert {(task["parameters"]["epsilon"], task["parameters"]["opinion_tolerance"]) for task in plan["tasks"]} == {
        (.3, .4)
    }
    assert plan["analysis_protocol"]["opinion_tolerance_policy"] == "fixed"


def test_parameter_replacements_recompute_ids_and_union_roles_after_collapsing_coordinates():
    selection = ExperimentSelection(parts=("measure",), parameters={"bins": 21, "quadrature": 3, "dt": 1.0})
    plan = design("main_smoke", selection=selection)
    ids = [t["id"] for t in plan["tasks"]]
    assert len(ids) == len(set(ids))
    assert any("numerics" in t["roles"] and "effects" in t["roles"] for t in plan["tasks"])
    for task in plan["tasks"]:
        spec = {name: value for name, value in task.items() if name not in ("id", "roles")}
        assert task["id"] == "measure_" + fingerprint(spec)[:20]
    filtered = design(
        "recommendation",
        selection=ExperimentSelection(parts=("measure",), parameters={"alpha": .04}, where={"ratio": (2.0,)}),
    )
    assert {t["parameters"]["ratio"] for t in filtered["tasks"]} == {2.0}


def test_manuscript_blueprint_remains_exact_and_derivations_are_explicit():
    assert fingerprint(design("manuscript_20261012")) == DESIGN_FINGERPRINT
    assert fingerprint(design("manuscript_20261012_smoke")) == SMOKE_DESIGN_FINGERPRINT
    derived = design("manuscript_20261012_smoke", selection=ExperimentSelection(parts=("pair",)))
    assert {t["kind"] for t in derived["tasks"]} == {"pair"}
    assert derived["selection"]["parts"] == ["pair"]
    assert fingerprint(derived) != SMOKE_DESIGN_FINGERPRINT


def test_derived_historical_blueprint_keeps_its_fixed_platform_support():
    plan = design(
        "manuscript_20261012_smoke", selection=ExperimentSelection(parameters={"epsilon": .3})
    )
    assert {(task["parameters"]["epsilon"], task["parameters"]["opinion_tolerance"]) for task in plan["tasks"]} == {
        (.3, .4)
    }


def test_cli_selection_is_round_trip_json_and_rejects_invalid_coordinates():
    chosen = parse_selection(
        ["measure", "pair"], ['opinion_method="measure_moving"'], ["ratio=2", "ratio=4"], ["stopping=null"]
    )
    assert ExperimentSelection.from_dict(chosen.to_dict()) == chosen
    assert chosen.where == {"ratio": (2, 4)}
    with pytest.raises(ValueError, match="unknown parameter"):
        ExperimentSelection(parameters={"unknown": 2})
    with pytest.raises(ValueError, match="finite JSON scalar"):
        ExperimentSelection(parameters={"bins": [81, 161]})
    with pytest.raises(ValueError, match="must be an integer"):
        ExperimentSelection(parameters={"bins": 21.0})
    with pytest.raises(ValueError, match="no experiment tasks"):
        design("smoke_scaling", selection=ExperimentSelection(parts=("micro",)))
    with pytest.raises(ValueError, match="duplicate replacement"):
        parse_selection(parameters=["bins=21", "bins=31"])


@pytest.mark.parametrize("blueprint_horizon", [None, .6])
def test_derived_blueprint_resumes_its_frozen_selected_horizon(tmp_path, blueprint_horizon):
    from experiments.paper_theory.study import plan

    selection = ExperimentSelection(parts=("pair",), parameters={"horizon": .04})
    frozen = plan(tmp_path, "manuscript_20261012_smoke", blueprint_horizon, selection=selection)
    original = (tmp_path / "plan.json").read_bytes()
    assert frozen["analysis_protocol"]["maximum_horizon_tau"] == .04
    assert plan(tmp_path, "manuscript_20261012_smoke", blueprint_horizon, resume=True) == frozen
    assert (tmp_path / "plan.json").read_bytes() == original


def test_selected_snapshot_uses_generic_status_without_a_checkpoint_run(tmp_path):
    from experiments.paper_theory.__main__ import main

    frozen = main(["plan", "--profile", "network_snapshot", "--part", "pair", "--set", "horizon=0.04",
                   "--work-dir", str(tmp_path)])
    status = main(["status", "--run-dir", str(tmp_path / "evidence" / "network_snapshot")])
    assert status["planned"] == len(frozen["tasks"]) == 1
    assert status["valid_raw_records"] == 0

@pytest.mark.parametrize("field", ["observable_fields", "snapshot_fields", "final_snapshot_fields"])
def test_selection_cannot_replace_the_study_archive_contract(field):
    with pytest.raises(ValueError, match="unknown request options"):
        ExperimentSelection(request_options={field: []})
