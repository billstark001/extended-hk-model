"""Peak agreement uses physical distributions and conditional process units."""

import json
from copy import deepcopy

import numpy as np
import pytest

from experiments.paper_theory.evidence.analyze import measure_tables, recommendation_rows
from experiments.paper_theory.evidence.peak_observations import (
    case_terminal_peaks,
    frame_terminal_peaks,
    matched_peak_bands,
    peak_comparison,
)
from experiments.paper_theory.evidence.solver_observations import cell_display_peaks
from experiments.paper_theory.scaling.analyze.comparison import scaling_rows
from theory.parameters import Parameters
from theory.release import release_clock
from theory.scaling import energy_curve_comparison


def test_recorded_uniform_cell_law_has_no_grid_comb_and_uses_physical_bandwidth():
    for bins in (21, 81, 161, 241, 321):
        peaks = cell_display_peaks(np.full(bins, 1 / bins), bins)
        assert peaks["display_peak_count_02pct"] == 1
        assert peaks["display_peak_sensitivity_consistent"]
    with pytest.raises(ValueError, match="declared grid"):
        cell_display_peaks([.5, .5], 81)


def test_microscopic_native_opinions_take_precedence_over_a_recorded_projection():
    parameters = {"bins": 81, "population": 4}
    masses = np.zeros(81)
    masses[40] = 1
    frame = {"microscopic_opinions": [-.7, -.69, .69, .7], "rho": masses}
    native = frame_terminal_peaks(frame, parameters, microscopic=True)
    assert native["terminal_peak_count"] == 2
    assert native["terminal_peak_basis"] == "microscopic_opinions"
    assert native["terminal_peak_grid_bins"] == ""
    projected = frame_terminal_peaks({"rho": masses}, parameters, microscopic=True)
    assert projected["terminal_peak_count"] == 1
    assert projected["terminal_peak_basis"] == "recorded_cell_distribution"
    assert projected["terminal_peak_grid_bins"] == 81
    assert peak_comparison(native, projected)["peak_agreement"] == "different_peaks"
    missing = frame_terminal_peaks({}, parameters, microscopic=True)
    assert peak_comparison(missing, native)["peak_agreement"] == "unknown"


def test_moving_peak_analysis_never_substitutes_its_b_cell_projection():
    case = {"opinion_method": "measure_moving", "bins": 81, "final_rho": np.full(81, 1 / 81),
            "final_native_positions": [-.6, 0, .6], "final_native_masses": [1 / 3] * 3}
    peaks = case_terminal_peaks(case)
    assert peaks["terminal_peak_count"] == 3
    assert peaks["terminal_peak_basis"] == "native_support"
    del case["final_native_positions"]
    assert case_terminal_peaks(case)["terminal_peak_status"] == "not_recorded"


class CollectedTables:
    def __init__(self):
        self.rows = {}

    def add(self, name, row):
        self.rows.setdefault(name, []).append(row)


def matched_records():
    parameters = Parameters(bins=241, population=40, alpha=.02, horizon=.06,
                            opinion_method="measure_moving").to_dict()
    pair = [{"step": step, "time": float(step), "positions": [0.0], "rho": [1.0],
             "node_energy": value, "edge_energy": value / 2}
            for step, value in enumerate((1.0, .6, .2, .1))]
    opinions = (np.full(40, .1), np.repeat([-.6, .6], 20), np.r_[np.repeat(-.6, 14), np.zeros(13), np.repeat(.6, 13)])
    result = []
    for branch, native in enumerate(opinions):
        energy = np.array((1., .7 - .05 * branch, .3 + .05 * branch, .1))
        frames = [{"step": step, "time": float(step), "exact_node_energy": float(value),
                   "exact_edge_energy": float(value / 2)} for step, value in enumerate(energy)]
        frames[-1]["microscopic_opinions"] = native
        task = {"id": f"view_{branch}", "source_task_id": f"micro_{branch}", "kind": "micro",
                "parameters": parameters, "initial": 0, "initial_seed": 17, "branch": branch,
                "process_seed": 24 + branch, "roles": ["matched"], "analysis_cohort": "producer-pair",
                "micro_producer": "original", "pair_producer": "new"}
        result.append({"task": task, "micro_task": {**task, "parameters": {**parameters, "bins": 161}},
                       "result": {"initial_hash": "complete-shared-state", "frames": frames,
                                  "pair": {"frames": pair}}})
    return result


def test_conditional_peak_groups_are_formed_before_bootstrap_and_can_reuse_cross_grid_energies():
    records = matched_records()
    tables = CollectedTables()
    protocol = {"bootstrap_seed": 123, "bootstrap_samples": 50, "confidence_level": .95}
    matched_peak_bands(records, protocol, tables)
    areas = [row for row in tables.rows["conditional_means_by_peaks"] if row["plateau_reference"] == "own_endpoint"]
    assert {row["peak_agreement"] for row in areas} == {"same_peaks", "different_peaks"}
    same = next(row for row in areas if row["peak_agreement"] == "same_peaks")
    different = next(row for row in areas if row["peak_agreement"] == "different_peaks")
    assert same["processes"] == 1 and same["process_seeds"] == "24"
    assert different["processes"] == 2 and different["process_seeds"] == "25,26"
    assert json.loads(different["micro_terminal_peak_counts"]) == [2, 3]
    assert different["micro_terminal_peak_count"] == ""
    assert same["micro_bins"] == 161 and same["pair_bins"] == 241 and not same["comparison_grid_compatible"]
    tau = np.arange(4) * .02
    expected = release_clock(tau, np.mean([[f["exact_node_energy"] for f in r["result"]["frames"]]
                                         for r in records[1:]], axis=0)).area
    assert different["node_mean"] == pytest.approx(expected)
    assert different["release_clock_diagnostic"]
    assert "node_relative_error" not in different
    assert different["node_release_clock_relative_change"] == pytest.approx(abs(different["pair_node_mean"] / expected - 1))
    curves = [row for row in tables.rows["matched_curves_by_peaks"]
              if row["peak_agreement"] == "same_peaks" and row["channel"] == "node"]
    assert all(row["lower"] == row["upper"] == "" for row in curves)
    gaps = tables.rows["matched_energy_gaps_by_peaks"]
    assert len(gaps) == 2
    same_gap = next(row for row in gaps if row["peak_agreement"] == "same_peaks")
    different_gap = next(row for row in gaps if row["peak_agreement"] == "different_peaks")
    expected_gap = energy_curve_comparison(
        tau, np.mean([[f["exact_node_energy"] for f in record["result"]["frames"]]
                      for record in records[1:]], axis=0),
        tau, [frame["node_energy"] for frame in records[0]["result"]["pair"]["frames"]],
        window_policy="pair_max_last_value",
    )
    assert different_gap["node_gap"] == pytest.approx(expected_gap["relative_mean_absolute_gap"])
    assert different_gap["node_gap"] == pytest.approx(1 / 15)
    assert different_gap["edge_gap"] == pytest.approx(different_gap["node_gap"])
    assert same_gap["node_lower"] is same_gap["node_upper"] is None
    assert different_gap["process_seeds"] == "25,26" and different_gap["total_processes"] == 3
    assert different_gap["initial_hash"] == "complete-shared-state"
    assert different_gap["micro_producer"] == "original" and different_gap["pair_producer"] == "new"
    assert different_gap["metric"] == "relative_mean_absolute_gap" and different_gap["calculation_scale"] == 1
    assert different_gap["reference"] == "conditional_microscopic_mean"


def test_legacy_projection_group_retains_its_original_grid_and_missing_distributions_are_separate():
    records = matched_records()
    for record in records:
        record["result"]["frames"][-1].pop("microscopic_opinions")
    masses = np.zeros(161)
    masses[80] = 1
    records[0]["result"]["frames"][-1]["rho"] = masses
    tables = CollectedTables()
    matched_peak_bands(records, {"bootstrap_seed": 1, "bootstrap_samples": 20, "confidence_level": .95}, tables)
    areas = tables.rows["conditional_means_by_peaks"]
    recorded = next(row for row in areas if row["peak_agreement"] == "same_peaks")
    assert recorded["micro_terminal_peak_grid_bins"] == 161
    assert recorded["micro_terminal_peak_basis"] == "recorded_cell_distribution"
    unknown = next(row for row in areas if row["peak_agreement"] == "unknown")
    assert unknown["processes"] == 2
    assert unknown["micro_terminal_peak_counts"] == "[]"
    unknown_gap = next(row for row in tables.rows["matched_energy_gaps_by_peaks"] if row["peak_agreement"] == "unknown")
    assert unknown_gap["processes"] == 2 and np.isfinite(unknown_gap["node_gap"])
    corrupt = deepcopy(records[0])
    corrupt["result"]["frames"][-1]["rho"] = np.ones(241)
    with pytest.raises(ValueError, match="declared grid"):
        matched_peak_bands([corrupt], {"bootstrap_seed": 1, "bootstrap_samples": 20, "confidence_level": .95}, CollectedTables())


def test_peak_group_energy_gap_uses_actual_prediction_window_before_last_value_hold():
    records = matched_records()
    # The prediction extends beyond the microscopic observations. Its last
    # segment must enter the gap rather than being dropped by display-grid interpolation.
    records[0]["result"]["pair"]["frames"][-1]["time"] = 5.
    tables = CollectedTables()
    matched_peak_bands(records, {"bootstrap_seed": 1, "bootstrap_samples": 20, "confidence_level": .95}, tables)
    row = next(value for value in tables.rows["matched_energy_gaps_by_peaks"]
               if value["peak_agreement"] == "same_peaks")
    tau = np.arange(4) * .02
    pair = records[0]["result"]["pair"]["frames"]
    expected = energy_curve_comparison(tau, [f["exact_node_energy"] for f in records[0]["result"]["frames"]],
        np.asarray([frame["time"] for frame in pair]) * .02, [frame["node_energy"] for frame in pair],
        window_policy="pair_max_last_value")
    assert row["comparison_horizon_tau"] == pytest.approx(.1)
    assert row["reference_held_duration_tau"] == pytest.approx(.04) and row["held_duration_tau"] == 0
    assert row["observed_coverage_status"] == "last_value_extended"
    assert row["node_gap"] == pytest.approx(expected["relative_mean_absolute_gap"])


def case(bins, alpha, positions):
    p = Parameters(bins=bins, quadrature=3, alpha=alpha, horizon=.04, record_tau=.02,
                   opinion_method="measure_moving").to_dict()
    positions = np.asarray(positions)
    masses = np.full(len(positions), 1 / len(positions))
    rho = np.zeros(bins)
    np.add.at(rho, np.minimum(((positions + 1) * bins / 2).astype(int), bins - 1), masses)
    return {**p, "source": f"case_{bins}_{alpha}.npz", "r": p["ratio"],
            "tau": np.array([0., .04]), "node_energy": np.array([.2, .1]), "edge_energy": np.array([.4, .2]),
            "diagnostics": {}, "final_rho": rho, "final_edge": p["degree"] * np.outer(rho, rho),
            "final_native_positions": positions, "final_native_masses": masses}


def test_numerical_controls_include_the_reference_grid_and_keep_peak_branch_changes():
    cases = [case(81, .02, [-.5, .5]), case(321, .02, [0.])]
    tasks = {c["source"].removesuffix(".npz"): {"id": c["source"].removesuffix(".npz"),
             "parameters": c, "roles": ["numerics"]} for c in cases}
    protocol = {"prefix_taus": [.04], "numerical_baseline": {"bins": 321, "quadrature": 3, "dt": 1},
                "plateau_window_tau": 20, "minimum_plateau_tau": 120, "plateau_relative_tolerance": 1e-4}
    rows = measure_tables(cases, tasks, protocol)[3]
    assert len(rows) == 4
    references = [row for row in rows if row["is_reference"]]
    assert len(references) == 2
    assert all(row["bins"] == row["reference_bins"] == 321 and row["relative_max"] == 0 for row in references)
    changed = [row for row in rows if not row["is_reference"]]
    assert all(row["terminal_peak_count"] == 2 and row["reference_terminal_peak_count"] == 1
               and row["peak_agreement"] == "different_peaks" for row in changed)


def test_numerical_controls_keep_requested_window_separate_from_early_stopping():
    import matplotlib.pyplot as plt

    from experiments.paper_theory.evidence.rate_grid_plots import draw_numerical_controls
    from theory.scaling import energy_curve_comparison

    cases = [case(81, .02, [-.5, .5]), case(321, .02, [0.])]
    for value, observed in zip(cases, (140., 160.)):
        value.update(horizon=480., tau=np.array([0., observed]))
    rows = comparison_fixture(cases, "numerics")[3]
    assert len(rows) == 4 and {row["horizon"] for row in rows} == {480.}
    changed = [row for row in rows if not row["is_reference"]]
    assert all(row["comparison_horizon_tau"] == 160. and row["observed_horizon_tau"] == 140.
               and row["distance_horizon_tau"] == 140.
               and row["reference_observed_horizon_tau"] == 160.
               and row["held_duration_tau"] == 20. for row in changed)
    assert all(row["mean_relative_change"] == pytest.approx(.125) for row in changed)
    by_id = {value["source"].removesuffix(".npz"): value for value in cases}
    for row in rows:
        current, reference = by_id[row["id"]], by_id[row["reference_id"]]
        energy = row["channel"] + "_energy"
        row.update(energy_curve_comparison(reference["tau"], reference[energy], current["tau"], current[energy],
                                           horizon=140.))
    # Full-energy L1 gaps use the same explicit T=140 window, without the
    # release-clock plateau subtraction underlying the separate 12.5% check.
    assert all(row["relative_mean_absolute_gap"] == pytest.approx(.03125) for row in changed)
    assert sorted(row["integrated_absolute_gap"] for row in changed) == pytest.approx([.875, 1.75])
    rows.extend({**row, "horizon": 120., "mean_relative_change": 99.} for row in list(rows))
    fig, _, metadata = draw_numerical_controls(rows, parameters={"horizon": 480.}, comparison_horizon=140.,
                                               window_policy="common_observed")
    assert metadata["parameters"]["horizon"] == 480.
    assert metadata["comparisons"] == 2 and metadata["reference_rows_omitted"] == 2
    assert metadata["control_labels"] == ["B81"]
    assert metadata["different_peak_comparisons"] == 2
    assert metadata["color_scale"] == "no_same_peak_values" and metadata["color_max"] is None
    assert [row["display_value"] for row in metadata["coverage_rows"]] == pytest.approx([3.125, 3.125])
    plt.close(fig)


def test_small_update_comparison_preserves_both_terminal_peak_counts():
    rows = scaling_rows([case(81, .01, [0.]), case(81, .02, [-.5, .5])])
    assert len(rows) == 2
    assert all(row["terminal_peak_count"] == 2 and row["reference_terminal_peak_count"] == 1
               and row["peak_agreement"] == "different_peaks" for row in rows)


def comparison_fixture(cases, role):
    tasks = {c["source"].removesuffix(".npz"): {"id": c["source"].removesuffix(".npz"),
             "parameters": c, "roles": [role]} for c in cases}
    protocol = {"prefix_taus": [.04], "numerical_baseline": {"bins": 321, "quadrature": 3, "dt": 1},
                "plateau_window_tau": 20, "minimum_plateau_tau": 120, "plateau_relative_tolerance": 1e-4}
    return measure_tables(cases, tasks, protocol)


def test_numerical_references_cannot_cross_declared_initial_laws():
    cases = []
    for initial, positions, scale in (("initial-A", [0.], 1), ("initial-B", [-.5, .5], 3)):
        for bins in (81, 321):
            value = case(bins, .02, positions)
            value.update(source=initial + "_" + value["source"], initial_specification=initial,
                         request_specification=f"recording-{initial}-{bins}")
            value["node_energy"] *= scale
            value["edge_energy"] *= scale
            cases.append(value)
    rows = comparison_fixture(cases, "numerics")[3]
    assert len(rows) == 8
    assert {row["initial_specification"] for row in rows} == {"initial-A", "initial-B"}
    assert all(row["initial_specification"] == row["reference_initial_specification"] for row in rows)
    assert all(row["reference_id"].startswith(row["initial_specification"]) for row in rows)
    assert all(row["reference_request_specification"] == f"recording-{row['initial_specification']}-321" for row in rows)
    assert all(row["peak_agreement"] == "same_peaks" and row["relative_max"] == 0 for row in rows)


def test_small_update_snapshot_references_cannot_cross_declared_initial_laws():
    cases = []
    for initial, positions in (("initial-A", [0.]), ("initial-B", [-.5, .5])):
        for alpha in (.01, .02):
            value = case(81, alpha, positions)
            value.update(source=initial + "_" + value["source"], initial_specification=initial,
                         request_specification=f"recording-{initial}-{alpha}",
                         snapshot_time=np.array([0., .04 / alpha]),
                         snapshot_rho=np.stack([value["final_rho"]] * 2),
                         snapshot_edge=np.stack([value["final_edge"]] * 2))
            cases.append(value)
    rows = comparison_fixture(cases, "scaling")[2]
    assert len(rows) == 2
    assert {row["initial_specification"] for row in rows} == {"initial-A", "initial-B"}
    assert all(row["initial_specification"] == row["reference_initial_specification"] for row in rows)
    assert all(row["alpha"] == .02 and row["reference_alpha"] == .01 and row["node_w1"] == 0 for row in rows)


def test_recommendation_ratios_keep_declared_initial_and_recording_identities():
    parameters = Parameters(opinion_method="measure_moving").to_dict()
    clocks = []
    for initial, peaks, means in (("initial-A", 1, (1., 2.)), ("initial-B", 2, (2., 1.))):
        for channel, mean in zip(("node", "edge"), means):
            clocks.append({**parameters, "initial_specification": initial, "request_specification": "recording-one",
                           "roles": "effects", "is_observed_endpoint": True, "channel": channel,
                           "mean_tau": mean, "plateau_confirmed": True, "reference_horizon_tau": 480,
                           "terminal_peak_count": peaks})
    rows = recommendation_rows(clocks)
    assert len(rows) == 2
    by_initial = {row["initial_specification"]: row for row in rows}
    assert by_initial["initial-A"]["delta"] == pytest.approx(np.log(2))
    assert by_initial["initial-B"]["delta"] == pytest.approx(-np.log(2))
    assert by_initial["initial-A"]["terminal_peak_count"] == 1
    assert by_initial["initial-B"]["terminal_peak_count"] == 2
