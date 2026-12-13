"""Release-time contrasts remain distinct from mean energy-curve discrepancies."""

import csv
from copy import deepcopy
from itertools import product

import matplotlib.pyplot as plt
import pytest

from experiments.paper_theory.evidence import matched_figures, selected_figures


def response_tables():
    clocks, gaps = [], []
    for rule_index, rule in enumerate(("hk", "deffuant")):
        for initial, epsilon, law_index in product((0, 1), (.2, .4, .8), range(3)):
            recommender, steepness = (("random", 1), ("opinion_random", 4), ("structure_random_l0", 4))[law_index]
            identity = dict(population=500, bins=161, quadrature=33, horizon=480, processes=8,
                            dynamics=rule, initial=initial, epsilon=epsilon,
                            recommender=recommender, steepness=steepness,
                            opinion_tolerance=.4, opinion_method="measure", ratio=2., alpha=.02,
                            dt=1., record_tau=.2, degree=15, recommendations=10)
            clocks.append({**identity, "plateau_reference": "own_endpoint", "node_mean": 10. * (law_index + 1),
                           "edge_mean": 20. * (law_index + 1),
                           "pair_node_mean": (5., 15., 1000.)[law_index],
                           "pair_edge_mean": (10., 30., 2000.)[law_index]})
            for channel_index, channel in enumerate(("node", "edge")):
                gap = .01 + .002 * law_index + .0004 * rule_index + .0002 * initial + .00001 * channel_index
                gaps.append({**identity, "channel": channel, "comparison_scope": "all_processes_conditional_mean",
                             "relative_mean_absolute_gap": gap, "lower": gap / 2, "upper": gap * 1.5,
                             "valid_fraction": 1., "window_policy": "pair_max_last_value",
                             "comparison_horizon_tau": 480., "coverage_status": "complete"})
    return {"conditional_means": clocks, "conditional_energy_gaps": gaps}


def test_response_panels_preserve_release_time_ratios_and_use_new_gap_bootstrap_values(tmp_path, monkeypatch):
    rendered = {}
    monkeypatch.setattr(selected_figures, "save", lambda figure, *args: rendered.update(figure=figure))
    metadata = selected_figures.response_factors(response_tables(), tmp_path)
    figure = rendered["figure"]
    assert [axis.get_ylabel() for axis in figure.axes[:2]] == ["Opinion4 / Random area"] * 2
    assert [axis.get_ylabel() for axis in figure.axes[2:]] == ["Mean energy gap (%)"] * 2
    with (tmp_path / "response_factors.csv").open(encoding="utf-8", newline="") as stream:
        contrasts = list(csv.DictReader(stream))
    assert all(float(row["microscopic_factor"]) == 2. for row in contrasts)
    assert all(float(row["map_factor"]) == 3. for row in contrasts)
    with (tmp_path / "energy_prediction_errors.csv").open(encoding="utf-8", newline="") as stream:
        errors = list(csv.DictReader(stream))
    assert len(errors) == 72
    assert all(.01 <= float(row["relative_mean_absolute_gap"]) < .02 for row in errors)
    assert all(float(row["lower"]) < float(row["relative_mean_absolute_gap"]) < float(row["upper"])
               for row in errors)
    assert all(row["comparison_scope"] == "all_processes_conditional_mean" for row in errors)
    assert "absolute_relative_error" not in errors[0]
    assert not (tmp_path / "area_prediction_errors.csv").exists()
    assert metadata["finite_error_rows"] == metadata["error_rows"] == 72
    assert metadata["stored_error_units"] == "fraction"
    assert metadata["normalized_energy_gap_ranges_percent"]["node"]["0.4"] == pytest.approx([1., 1.46])
    assert "conditional microscopic mean energy curve" in metadata["caption"]
    assert "not an observed tail" in metadata["caption"]
    plt.close(figure)


def test_response_errors_do_not_fall_back_to_theta_or_pool_peak_groups(tmp_path):
    tables = response_tables()
    del tables["conditional_energy_gaps"]
    with pytest.raises(ValueError, match="all-process conditional energy gaps"):
        selected_figures.response_factors(tables, tmp_path)
    tables = response_tables()
    tables["conditional_energy_gaps"][0]["comparison_scope"] = "same_peaks"
    with pytest.raises(ValueError, match="not terminal peak subgroups"):
        selected_figures.response_factors(tables, tmp_path)


def test_historical_matched_layout_uses_the_formal_gap_renderer(tmp_path, monkeypatch):
    tables = {matched_figures.CURVES: [{"raw": True}], matched_figures.GAPS: [{"gap": True}]}
    received = []
    monkeypatch.setattr(matched_figures, "render", lambda source, output: received.append(source) or {"metric": "relative_mean_absolute_gap"})
    result = selected_figures.render(tables, tmp_path, include={"matched"})
    assert received == [tables]
    assert result["matched"]["metric"] == "relative_mean_absolute_gap"


def test_historical_theta_area_tables_cannot_regenerate_the_retired_matched_main_panel(tmp_path):
    with pytest.raises(ValueError, match="raw peak-group curves and normalized energy-gap statistics"):
        selected_figures.render({"conditional_means": [], "matched_curves": []}, tmp_path, include={"matched"})


def moving_tables():
    tables = response_tables()
    for values in tables.values():
        for row in values:
            row.update(bins=241, processes=4, opinion_method="measure_moving",
                       moving_representation_version="moving_moment_v1", moving_supports_per_bin=1,
                       moving_hk_closure="default", moving_structure_mode="default",
                       opinion_tolerance=row["epsilon"])
            if "relative_mean_absolute_gap" in row:
                for name in ("relative_mean_absolute_gap", "lower", "upper"):
                    row[name] *= .25
    return tables


def test_response_defaults_select_current_moving_grid_and_preserve_historical_explicit_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(selected_figures, "save", lambda figure, *args: plt.close(figure))
    old, current = response_tables(), moving_tables()
    combined = {name: old[name] + current[name] for name in old}
    # Unrelated population release clocks have no matched all-process gap
    # receipt, and therefore cannot change this matched study's cohort.
    combined["conditional_means"].append({**old["conditional_means"][0], "horizon": 120, "processes": 4})
    metadata = selected_figures.response_factors(combined, tmp_path)
    assert metadata["parameters"]["bins"] == 241
    assert metadata["parameters"]["opinion_method"] == "measure_moving"
    assert metadata["process_counts"] == [4]
    assert metadata["opinion_tolerance_relation"] == "R=epsilon"
    assert metadata["configurations_per_channel_and_epsilon"] == 12
    assert metadata["normalized_energy_gap_ranges_percent"]["node"]["0.4"] == pytest.approx([.25, .365])
    metadata = selected_figures.response_factors(combined, tmp_path, parameters={"opinion_method": "measure"})
    assert metadata["parameters"]["bins"] == 161
    assert metadata["process_counts"] == [8]
    assert metadata["normalized_energy_gap_ranges_percent"]["node"]["0.4"] == pytest.approx([1., 1.46])


def test_response_configuration_counts_follow_selected_initials_rules_and_confidence(tmp_path, monkeypatch):
    monkeypatch.setattr(selected_figures, "save", lambda figure, *args: plt.close(figure))
    tables = moving_tables()
    for values in tables.values():
        for row in values:
            row["initial"] += 3
    metadata = selected_figures.response_factors(tables, tmp_path,
                                                parameters={"dynamics": "hk", "epsilon": .4, "initial": 3})
    assert metadata["initial_states"] == [3]
    assert metadata["confidence_radii"] == [.4]
    assert metadata["dynamics_present"] == ["hk"]
    assert metadata["configurations_per_channel_and_epsilon"] == 3
    assert metadata["ratio_rows"] == 2
    assert metadata["error_rows"] == 6


def test_response_ambiguous_nonpreferred_scientific_population_requires_explicit_selection(tmp_path):
    first, second = deepcopy(response_tables()), deepcopy(response_tables())
    for tables, population in ((first, 1000), (second, 2000)):
        for values in tables.values():
            for row in values:
                row["population"] = population
    combined = {name: first[name] + second[name] for name in first}
    with pytest.raises(ValueError, match="select population explicitly"):
        selected_figures.response_factors(combined, tmp_path)
