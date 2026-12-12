"""Publication changes select numerical methods without changing other studies."""

from experiments.paper_theory.evidence.design import design
from experiments.paper_theory.evidence.selection import ExperimentSelection


def test_scaling_extends_the_legal_update_scan_with_moving_b241():
    plan = design("scaling", selection=ExperimentSelection(parts=("measure",)))
    assert {t["parameters"]["alpha"] for t in plan["tasks"]} == {.0025, .005, .01, .02, .04, .08}
    assert {t["parameters"]["bins"] for t in plan["tasks"]} == {241}
    assert {t["parameters"]["opinion_method"] for t in plan["tasks"]} == {"measure_moving"}
    assert all(t["parameters"]["alpha"] * t["parameters"]["ratio"] <= 1 for t in plan["tasks"])


def test_recommendation_retains_the_original_rate_scan_at_alpha_point_02():
    plan = design("recommendation")
    parameters = [t["parameters"] for t in plan["tasks"]]
    assert {p["alpha"] for p in parameters} == {.02}
    assert {p["ratio"] for p in parameters} == {0, .125, .25, .5, 1, 2, 4, 8, 10, 16, 32}
    assert {(p["bins"], p["opinion_method"]) for p in parameters} == {(241, "measure_moving")}


def test_matched_prediction_uses_b241_without_an_extra_solver_comparison_campaign():
    plan = design("matched")
    assert {t["parameters"]["bins"] for t in plan["tasks"]} == {241}
    assert {t["parameters"]["opinion_method"] for t in plan["tasks"] if t["kind"] == "pair"} == {"measure_moving"}
    assert {t["parameters"].get("opinion_method", "measure") for t in plan["tasks"] if t["kind"] == "micro"} == {"measure"}


def test_numerical_grid_comparison_includes_four_resolutions_and_names_its_reference():
    plan = design("numerics")
    grid = [t["parameters"] for t in plan["tasks"] if t["parameters"]["quadrature"] == 33 and t["parameters"]["dt"] == 1]
    assert {p["bins"] for p in grid} == {81, 161, 241, 321}
    assert {p["opinion_method"] for p in grid} == {"measure_moving"}
    assert plan["analysis_protocol"]["numerical_baseline"] == {"bins": 241, "quadrature": 33, "dt": 1}


def test_population_study_and_frozen_historical_blueprint_keep_their_original_defaults():
    for profile in ("population", "manuscript_20261012"):
        plan = design(profile)
        assert {t["parameters"]["bins"] for t in plan["tasks"] if "population" in t["roles"]} == {161}
        assert all(t["parameters"].get("opinion_method", "measure") == "measure" for t in plan["tasks"])
