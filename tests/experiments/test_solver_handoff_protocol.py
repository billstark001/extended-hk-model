"""Scientific gates for finite-account candidates, events and versioned designs."""

import json
import shutil
from dataclasses import asdict, replace
from random import Random

import numpy as np
import pytest

from experiments.paper_theory.evidence.design import PROFILES, design
from experiments.paper_theory.evidence.finite_accounts import (
    audit,
    candidate_weights,
    enumerate_lists,
    list_moments,
    sample_candidates,
)
from experiments.paper_theory.evidence.outcomes import (
    BOUND_CHECK_ABSOLUTE_TOLERANCE,
    OutcomeProtocol,
    from_micro_result,
    observe,
    summarize,
)
from experiments.paper_theory.evidence.selection import ExperimentSelection
from experiments.paper_theory.evidence.solver_observations import tables, w1


def mixed_method_plan():
    """A small scientific selection, with no special execution-batch profile."""
    options = dict(parts=("measure",), parameters={"bins": 9, "quadrature": 3},
                   where={"dynamics": ("hk",), "recommender": ("random",), "ratio": (2.0,)},
                   request_options={"stopping": None})
    fixed = design("smoke_recommendation", .08, selection=ExperimentSelection(**options))
    options["parameters"] = {**options["parameters"], "opinion_method": "measure_moving"}
    moving = design("smoke_recommendation", .08, selection=ExperimentSelection(**options))
    fixed["tasks"].extend(moving["tasks"])
    fixed["analysis_protocol"]["scientific_methods"] = ["measure", "measure_moving"]
    fixed["analysis_protocol"]["claim_scope"] = "native-support software fixture; fixed finite horizon"
    return fixed


def test_solver_comparisons_use_parameterized_experiments():
    assert not any(profile.startswith("solver_") for profile in PROFILES)
    plan = mixed_method_plan()
    assert len(plan["tasks"]) == 2
    assert {t["parameters"].get("opinion_method", "measure") for t in plan["tasks"]} == {"measure", "measure_moving"}
    assert all("stopping" not in t["request_options"] for t in plan["tasks"])


def test_single_center_account_oracle_is_unavailable_after_self_exclusion():
    result = audit()
    center = result["single_center_N500"]
    assert center["iid"]["first_center_probability"] == pytest.approx(256 / 755)
    for variant in ("exclude_self", "exclude_followees", "without_replacement"):
        assert center[variant]["first_center_probability"] == 0
    assert center["without_replacement"]["positive_candidates"] == 484


def test_exact_weighted_lists_retain_account_identity_and_depletion():
    weights = candidate_weights((0, 0, 0.3, -0.3), 0, tolerance=.4, followees=(2,))
    assert weights[0] == weights[2] == 0
    assert weights[1] == 1
    law = enumerate_lists(weights, 10)
    assert sum(law.values()) == pytest.approx(1)
    assert set(law) == {(1, 3), (3, 1)}
    assert list_moments(law, (1,))["mean"] == pytest.approx(1)
    assert list_moments(law, (1,))["variance"] == pytest.approx(0)
    sample = sample_candidates(weights, 10, Random(17))
    assert set(sample) == {1, 3} and len(sample) == 2
    assert enumerate_lists((0, 0), 10) == {(): 1}
    assert sample_candidates((0, 0), 10, Random(17)) == ()
    with pytest.raises(ValueError, match="budget"):
        enumerate_lists((1,) * 20, 10)


def test_exponential_race_order_matches_exact_first_draw_and_is_seeded():
    rng = Random(27011)
    first = [sample_candidates((1, 3, 0), 2, rng)[0] for _ in range(10_000)]
    assert first.count(1) / len(first) == pytest.approx(.75, abs=.015)
    assert sample_candidates((1, 3, 0), 2, Random(8)) == sample_candidates((1, 3, 0), 2, Random(8))


def test_consensus_event_is_strict_and_sparse_time_is_an_interval():
    p = OutcomeProtocol(4, delta=.01, bounded_convex_updates=True)
    row = observe([0, 1, 2], [[-.1, .1], [0, .01], [0, .009]], p, initial="A", process=0)
    assert row["status"] == "consensus_interval"
    assert (row["event_time_lower"], row["event_time_upper"]) == (1, 2)
    exact = observe([0, 1, 2], [[-.1, .1], [0, .01], [0, .009]], replace(p, every_opportunity_observed=True), initial="A", process=0)
    assert exact["status"] == "consensus_exact" and exact["event_time_lower"] == 2


def test_separation_certificate_requires_bounded_update_contract_and_strict_gap():
    p = OutcomeProtocol(4, every_opportunity_observed=True)
    paths = dict(times=[0, 4], opinions=[[-.3, .3], [-.3, .3]], initial=0, process=0)
    assert observe(protocol=p, **paths)["status"] == "administrative_censor"
    assert observe(protocol=replace(p, bounded_convex_updates=True), **paths)["status"] == "certified_separation"
    boundary = observe([0, 4], [[0, .4], [0, .4]], replace(p, bounded_convex_updates=True), initial=0, process=0)
    assert boundary["status"] == "administrative_censor"


def test_state_stop_and_failure_are_not_administrative_censoring():
    p = OutcomeProtocol(4, bounded_convex_updates=True)
    kwargs = dict(times=[0, 1], opinions=[[-.1, .1], [-.1, .1]], protocol=p, initial=0, process=0)
    assert observe(**kwargs, terminal_reason="state_stop")["status"] == "incomplete"
    assert observe(**kwargs, terminal_reason="failed")["status"] == "failed"
    with pytest.raises(ValueError, match="all actual"):
        observe([0], [[np.nan]], p, initial=0, process=0)


def test_distribution_weights_initials_equally_and_retains_censor_bounds():
    p = OutcomeProtocol(4, delta=.01, bounded_convex_updates=True)
    rows = [observe([0, 1, 2], [[-.1, .1], [0, .01], [0, .009]], p, initial="A", process=0)]
    rows += [observe([0, 4], [[-.1, .1], [-.1, .1]], p, initial="B", process=i) for i in range(3)]
    result = summarize(rows)
    assert result["equal_initial_weight"]["probability_lower"] == .5
    assert result["equal_initial_weight"]["restricted_mean_lower"] == 2.5
    assert result["equal_initial_weight"]["restricted_mean_upper"] == 3
    early = observe([0, 1], [[-.1, .1], [-.1, .1]], p, initial="C", process=0, terminal_reason="state_stop")
    uncertain = summarize([early])["equal_initial_weight"]
    assert uncertain["probability_lower"] == 0 and uncertain["probability_upper"] == 1
    assert uncertain["restricted_mean_lower"] == 1 and uncertain["restricted_mean_upper"] == 4
    with pytest.raises(ValueError, match="duplicate"):
        summarize([early, early])
    failed = observe([0, 1], [[-.1, .1], [-.1, .1]], p, initial="D", process=0, terminal_reason="failed")
    missing = summarize([rows[0], failed])
    assert missing["equal_initial_weight"]["probability_lower"] is None
    assert missing["all_planned_initials_failure_missing_sensitivity"]["probability_lower"] == .5
    assert missing["all_planned_initials_failure_missing_sensitivity"]["probability_upper"] == 1
    assert missing["initials_without_valid_processes"] == 1 and not missing["complete_process_coverage"]


def test_actual_support_comparison_does_not_invent_a_uniform_native_axis():
    from theory.parameters import Parameters

    p = Parameters(bins=2, horizon=.04, alpha=.02, quadrature=3)
    fixed = {**p.to_dict(), "source": "old.npz", "tau": np.array([0, .04]), "node_energy": np.array([.2, .1]),
             "edge_energy": np.array([.3, .15]), "diagnostics": {}, "final_rho": np.array([.5, .5]),
             "final_edge": 15 * np.full((2, 2), .25)}
    moving = {**fixed, **replace(p, opinion_method="measure_moving").to_dict(), "source": "moving.npz",
              "final_native_positions": np.array([-.3, .3, 0, 0]), "final_native_masses": np.array([.5, .5, 0, 0]),
              "final_native_edge": 15 * np.outer([.5, .5, 0, 0], [.5, .5, 0, 0])}
    summaries, _, comparisons = tables([fixed, moving])
    assert summaries[1]["variance"] == pytest.approx(.09)
    assert summaries[1]["source_marginal_max_error"] == 0
    assert comparisons[0]["final_actual_w1"] == pytest.approx(.2)
    assert w1(np.array([0]), np.array([1]), np.array([.1]), np.array([1])) == pytest.approx(.1)


def test_mixed_method_native_bundle_relocates_and_plots_without_raw_solver_inputs(tmp_path):
    from common.experiments.plans import freeze_plan
    from experiments.paper_theory.evidence.analyze import analyze
    from experiments.paper_theory.evidence.bundle import Bundle, export_raw
    from experiments.paper_theory.evidence.figures import Analysis
    from experiments.paper_theory.evidence.figures import plot

    plan = mixed_method_plan()
    plan["tasks"] = [t for t in plan["tasks"] if t["parameters"]["dynamics"] == "hk" and t["parameters"]["recommender"] == "random"]
    source = tmp_path / "raw-source"
    freeze_plan(source / "plan.json", plan)
    raw = source / "measure" / "raw"
    raw.mkdir(parents=True)
    for t in plan["tasks"]:
        b = t["parameters"]["bins"]
        rho = np.full(b, 1 / b)
        data = dict(tau=np.array([0, .08]), node_energy=np.array([.2, .1]), edge_energy=np.array([.3, .15]),
                    final_rho=rho, final_edge=15 * np.outer(rho, rho), metadata=np.array(json.dumps(t)),
                    diagnostics=np.array(json.dumps({"converged": False})))
        if t["parameters"].get("opinion_method") == "measure_moving":
            m = np.r_[rho, np.zeros(b)]
            data.update(final_native_positions=np.r_[-1 + (np.arange(b) + .5) * 2 / b, np.zeros(b)],
                        final_native_masses=m, final_native_edge=15 * np.outer(m, m))
        np.savez(raw / (t["id"] + ".npz"), **data)
    bundle = tmp_path / "bundle"
    export_raw(source, bundle)
    with Bundle(bundle) as exported:
        tasks = list(exported.tasks.values())
        assert {r["parameters"].get("opinion_method", "measure") for r in tasks} == {"measure", "measure_moving"}
    relocated = tmp_path / "relocated"
    shutil.copytree(bundle, relocated)
    report = analyze(relocated)
    assert report["planned"] == report["completed"] == 2
    assert not report["missing"]
    analysis = Analysis(relocated)
    assert len(analysis.rows("solver_method_comparisons", None)) == 1
    summaries = analysis.rows("solver_summary", None)
    analysis.close()
    assert {int(r["native_slots"]) for r in summaries} == {9, 18}
    destination = plot(relocated)
    assert (destination / "energy_001.png").is_file()
    assert (destination / "energy_001.pdf").is_file()


def test_fixed_physical_kde_reports_prominence_sensitivity_and_endpoint_peaks():
    from experiments.paper_theory.evidence.solver_observations import display_peaks

    peaks = display_peaks(np.array([-.3, 0, .3]), np.array([.495, .01, .495]))
    assert peaks["display_peak_count_01pct"] == peaks["display_peak_count_02pct"] == 3
    assert peaks["display_peak_count_05pct"] == 2
    assert not peaks["display_peak_sensitivity_consistent"]
    endpoints = display_peaks(np.array([-1., 1.]), np.array([.5, .5]))
    assert endpoints["display_peak_count_02pct"] == 2
    single = display_peaks(np.array([.123]), np.array([1.]))
    assert single["display_peak_count_02pct"] == 1
    assert not single["display_single_peak_is_consensus_event"]


def test_method_groups_and_nonlinear_acceptance_use_declared_native_supports():
    from experiments.paper_theory.evidence.analyze import key, pairing_excess, scaling_display
    from experiments.paper_theory.evidence.solver_observations import compression_rows
    from theory.parameters import Parameters

    p = Parameters()
    assert key(p.to_dict()) == key(asdict(p))
    assert key(p.to_dict()) != key(replace(p, opinion_method="measure_moving").to_dict())
    base = dict(dynamics="hk", recommender="random", steepness=1, epsilon=.4, r=2., alpha=.02,
                reference_alpha=.01, relative_max=.1)
    assert len(scaling_display([base, {**base, "opinion_method": "measure_moving", "relative_max": .2}])) == 2
    frame = dict(positions=[-.1, .1], rho=[.5, .5], edge=[[0, .5], [.5, 0]],
                 projected_rho=[.5, .5], projected_edge=[[0, .5], [.5, 0]])
    assert pairing_excess(frame, .4, 2) == pytest.approx(0)
    case = {**replace(p, opinion_method="measure_moving").to_dict(), "source": "x.npz",
            "snapshot_moving_ledger_steps": [1], "snapshot_moving_ledgers": [
                {"weighted_abs_row_mean_residual": .1, "max_bin_mass_residual": 1e-16,
                 "before": {"mass": 1}, "compressed": {"mass": 1}, "per_bin": []}]}
    row = compression_rows([case])[0]
    assert row["weighted_abs_row_mean_residual"] == .1 and not row["interval_cumulative"]
    assert row["before_mass"] == row["compressed_mass"] == 1


def test_sparse_nonmonotone_path_cannot_certify_true_first_passage():
    ambiguous = OutcomeProtocol(2, delta=.01)
    with pytest.raises(ValueError, match="sparse nonmonotone"):
        observe([0, 2], [[-.1, .1], [-.1, .1]], ambiguous, initial=0, process=0)
    exact = observe([0, 1, 2], [[-.1, .1], [0, .001], [-.1, .1]],
                    replace(ambiguous, every_opportunity_observed=True), initial=0, process=0)
    assert exact["event_time_lower"] == exact["event_time_upper"] == 1
    assert exact["status"] == "consensus_exact" and exact["last_diameter"] == .2


def test_bounded_path_checks_growth_tolerance_hull_and_separation_conflict():
    p = OutcomeProtocol(2, delta=.01, bounded_convex_updates=True)
    with pytest.raises(ValueError, match="diameter increased"):
        observe([0, 2], [[0, .2], [0, .200001]], p, initial=0, process=0)
    row = observe([0, 2], [[0, .2], [0, .2 + BOUND_CHECK_ABSOLUTE_TOLERANCE / 2]], p, initial=0, process=0)
    assert row["status"] == "administrative_censor"
    with pytest.raises(ValueError, match="earlier opinion hull"):
        observe([0, 2], [[0, .2], [.1, .3]], p, initial=0, process=0)
    with pytest.raises(ValueError, match="separation certificate conflicts"):
        observe([0, 2], [[-.3, .3], [0, .001]], p, initial=0, process=0)


def test_micro_reader_rechecks_every_opportunity_bounded_contract_and_event_metadata():
    import copy

    def frame(step, minimum, maximum, gap):
        return dict(step=step, time=step, tau=step, minimum=minimum, maximum=maximum,
                    diameter=maximum - minimum, largest_gap=gap)

    result = {"frames": [{"exact_variance": .001}], "outcome": {
        "protocol": dict(schema="finite-account-outcomes-v1", diameter_tolerance=.01, certify_separation=True),
        "horizon_tau": 2., "terminal_reason": "administrative_horizon", "consensus_step": None, "separation_step": None,
        "extrema": [frame(0, -.1, .1, .1), frame(1, -.08, .08, .08), frame(2, -.06, .06, .06)]}}
    assert from_micro_result(result, epsilon=.4, initial=0, process=0)["status"] == "administrative_censor"
    broken = copy.deepcopy(result)
    broken["outcome"]["extrema"][1] = frame(1, -.11, .11, .11)
    with pytest.raises(ValueError, match="diameter increased"):
        from_micro_result(broken, epsilon=.4, initial=0, process=0)
    conflict = copy.deepcopy(result)
    conflict["outcome"].update(consensus_step=2, separation_step=0, extrema=[frame(0, -.3, .3, .6), frame(1, -.2, .2, .4), frame(2, 0, .001, .001)])
    with pytest.raises(ValueError, match="separation certificate conflicts"):
        from_micro_result(conflict, epsilon=.4, initial=0, process=0)
    clock = copy.deepcopy(result)
    clock["outcome"]["extrema"][1]["tau"] = .8
    with pytest.raises(ValueError, match="every-opportunity physical/scaled clock"):
        from_micro_result(clock, epsilon=.4, initial=0, process=0)
