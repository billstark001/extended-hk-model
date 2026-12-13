"""Matched publication plots keep method-specific terminal-peak cohorts separate."""

from copy import deepcopy

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from common.io.tables import csv_rows
from common.experiments.artifacts import ArtifactStage
from common.storage.documents import DocumentStore
from experiments.paper_theory.evidence import matched_figures as figures
from experiments.paper_theory.evidence.rate_grid_plots import field
from experiments.paper_theory.evidence.solver_observations import method_identity


def tables(*, methods=("measure", "measure_moving"), categories=figures.CATEGORIES):
    curves, gaps = [], []
    for method in methods:
        for category_index, category in enumerate(categories):
            metadata = {
                "dynamics": "hk", "recommender": "random", "steepness": 1.,
                "epsilon": .4, "bins": 241, "quadrature": 33, "population": 500,
                "alpha": .02, "ratio": 2., "dt": 1., "horizon": 480., "degree": 15,
                "recommendations": 10, "opinion_tolerance": .4, "record_tau": .1,
                "opinion_method": method, "initial": 0, "initial_hash": "a" * 64,
                "producer_cohort": "cohort_" + method, "micro_producer": "micro-binary",
                "pair_producer": "pair-" + method, "peak_agreement": category,
                "peak_group_processes": category_index + 1, "total_processes": 8,
                "processes": category_index + 1, "process_seeds": "1,2",
                "micro_terminal_peak_basis": "recorded_cell_distribution",
                "pair_terminal_peak_basis": "native_atomic_distribution",
                "micro_terminal_peak_grid_bins": 161, "pair_terminal_peak_grid_bins": 241,
                "comparison_grid_compatible": "False",
            }
            if method == "measure_moving":
                metadata.update(moving_representation_version="moving_moment_v1", moving_supports_per_bin=2,
                                moving_hk_closure="finite_count_gaussian", moving_structure_mode="histogram_l0")
            gaps.append({**metadata, "metric": "relative_mean_absolute_gap", "window_policy": "pair_max_last_value",
                         "reference": "conditional_microscopic_mean",
                         "node_gap": .12, "node_lower": .1, "node_upper": .14,
                         "edge_gap": .06, "edge_lower": .04, "edge_upper": .08})
            for channel in ("node", "edge"):
                for tau, energy in ((0., .1), (1., .06), (480., .01)):
                    curves.append({**metadata, "channel": channel, "tau": tau,
                                   "mean": energy, "lower": energy * .9, "upper": energy * 1.1,
                                   "pair": energy * .8})
    return {figures.CURVES: curves, figures.GAPS: gaps}


def test_categories_keep_both_methods_and_method_specific_counts(tmp_path, monkeypatch):
    saved = {}

    def capture(figure, stem):
        saved[stem.name] = figure
        plt.close(figure)

    monkeypatch.setattr(figures, "save", capture)
    result = figures.render(tables(), tmp_path)
    assert result["methods_present"] == ["measure", "measure_moving"]
    assert result["methods_missing"] == []
    assert set(saved) == {"matched", "matched_same_peaks", "matched_different_peaks", "matched_unknown"}
    assert all(result["categories"][category]["gap_groups"] == 2 for category in figures.CATEGORIES)
    assert len(saved["matched"].axes) == 4
    same = saved["matched"].axes[0]
    assert {line.get_marker() for line in same.lines} >= {"x", "+"}
    notes = [text.get_text() for axis in saved["matched_same_peaks"].axes for text in axis.texts]
    assert any("F=1/8" in text and "M=1/8" in text for text in notes)
    assert "piecewise-uniform cell distribution" in result["caption"]
    assert result["metric"] == "relative_mean_absolute_gap" and result["display_scale"] == 100.
    assert result["point_definition"] == "normalized_L1_of_conditional_microscopic_mean_and_prediction"
    assert "not a mean of individual-trajectory errors" in result["caption"]
    assert "can differ between fixed and moving" in result["caption"]


def test_mixed_typed_tables_keep_omitted_fixed_method_after_nullable_roundtrip(tmp_path, monkeypatch):
    original = tables(categories=("same_peaks", "different_peaks"))
    for rows in original.values():
        for row in rows:
            if row["opinion_method"] == "measure":
                row.pop("opinion_method")
    with DocumentStore(tmp_path / "observations.sqlite") as store:
        stage = ArtifactStage(store)
        for name, rows in original.items():
            stage.write(name, rows)
        restored = {name: list(stage.rows(name)) for name in original}
    fixed = restored[figures.GAPS][0]
    assert "opinion_method" in fixed and fixed["opinion_method"] is None
    assert field(fixed, "opinion_method") == "measure"
    assert field(fixed, "moving_representation_version") == ""
    assert method_identity(fixed) == method_identity({"opinion_method": "measure"})
    saved = {}
    monkeypatch.setattr(figures, "save", lambda figure, stem: (saved.update({stem.name: figure}), plt.close(figure)))
    result = figures.render(restored, tmp_path / "figures")
    assert result["methods_present"] == ["measure", "measure_moving"]
    assert not result["methods_missing"]
    assert all(result["categories"][category]["gap_groups"] == 2
               for category in ("same_peaks", "different_peaks"))
    assert {line.get_marker() for line in saved["matched"].axes[0].lines} >= {"x", "+"}
    exported = list(csv_rows(tmp_path / "figures/matched_peak_groups.csv"))
    assert {row["opinion_method"] for row in exported} == {"measure", "measure_moving"}


def test_empty_csv_method_uses_the_declared_fixed_solver_default():
    row = {"opinion_method": "", "moving_representation_version": ""}
    assert field(row, "opinion_method") == "measure"
    assert method_identity(row) == method_identity({})


def test_missing_method_and_empty_category_are_explicit_without_fake_points(tmp_path, monkeypatch):
    saved = {}
    monkeypatch.setattr(figures, "save", lambda figure, stem: (saved.update({stem.name: figure}), plt.close(figure)))
    result = figures.render(tables(methods=("measure_moving",), categories=("same_peaks",)), tmp_path)
    assert result["methods_missing"] == ["measure"]
    assert result["categories"]["different_peaks"]["gap_groups"] == 0
    different = saved["matched"].axes[1]
    assert not different.lines
    assert any("No processes" in text.get_text() for text in different.texts)
    assert "matched_unknown" not in saved


def test_single_process_mean_is_visible_when_its_interval_is_unavailable(tmp_path, monkeypatch):
    data = tables(methods=("measure_moving",), categories=("same_peaks",))
    for row in data[figures.GAPS]:
        for key in ("node_lower", "node_upper", "edge_lower", "edge_upper"):
            row[key] = ""
    saved = {}
    monkeypatch.setattr(figures, "save", lambda figure, stem: (saved.update({stem.name: figure}), plt.close(figure)))
    figures.render(data, tmp_path)
    panel = saved["matched"].axes[0]
    assert {line.get_marker() for line in panel.lines} >= {"o", "+"}
    assert not panel.collections


def test_gap_of_mean_and_bootstrap_interval_are_converted_to_percent_only_for_display(tmp_path, monkeypatch):
    data = tables(categories=("same_peaks",))
    for row in data[figures.GAPS]:
        row.update(node_mean=99., pair_node_mean=80., edge_mean=77., pair_edge_mean=66.)
    saved = {}
    monkeypatch.setattr(figures, "save", lambda figure, stem: (saved.update({stem.name: figure}), plt.close(figure)))
    result = figures.render(data, tmp_path)
    for index, point, bounds in ((0, 12., [10., 14.]), (2, 6., [4., 8.])):
        panel = saved["matched"].axes[index]
        assert panel.get_ylabel() == ("Node" if index == 0 else "Edge") + " energy gap (%)"
        assert all(list(line.get_ydata()) == [point] for line in panel.lines)
        assert len(panel.collections) == 2
        for collection in panel.collections:
            np.testing.assert_allclose(collection.get_segments()[0][:, 1], bounds)
    exported = list(csv_rows(tmp_path / result["counts_table"]))
    assert all(float(row["node_gap"]) == .12 and float(row["node_lower"]) == .1 for row in exported)
    assert result["stored_gap_units"] == "fraction"
    assert "complete conditional mean curve" in result["caption"]


def test_old_release_area_tables_cannot_supply_formal_energy_gap_points(tmp_path):
    data = tables()
    data["conditional_means_by_peaks"] = data.pop(figures.GAPS)
    with pytest.raises(ValueError, match="matched_energy_gaps_by_peaks"):
        figures.render(data, tmp_path)
    data[figures.GAPS] = data.pop("conditional_means_by_peaks")
    data[figures.GAPS][0]["reference"] = "mean_of_individual_path_errors"
    with pytest.raises(ValueError, match="conditional microscopic mean"):
        figures.render(data, tmp_path)


def test_raw_energy_pages_keep_recorded_means_predictions_and_bands(tmp_path, monkeypatch):
    data = tables(categories=("same_peaks",))
    original = deepcopy(data)
    saved = {}
    monkeypatch.setattr(figures, "save", lambda figure, stem: (saved.update({stem.name: figure}), plt.close(figure)))
    figures.render(data, tmp_path)
    panel = saved["matched_same_peaks"].axes[0]
    for index, line in enumerate(panel.lines):
        expected = np.array([.1, .06, .01]) * (.8 if index % 2 else 1)
        np.testing.assert_allclose(line.get_ydata(), expected)
    for band in panel.collections:
        values = band.get_paths()[0].vertices[:, 1]
        assert values.min() == pytest.approx(.009) and values.max() == pytest.approx(.11)
    assert data == original


@pytest.mark.parametrize("lower,upper", ((-.01, .14), (.2, .1), (.1, None)))
def test_invalid_energy_gap_intervals_are_rejected(tmp_path, lower, upper):
    data = tables()
    data[figures.GAPS][0].update(node_lower=lower, node_upper=upper)
    with pytest.raises(ValueError, match="nonnegative and ordered"):
        figures.render(data, tmp_path)


@pytest.mark.parametrize("kind", ("duplicate_gap", "duplicate_time", "mixed_population"))
def test_ambiguous_scientific_inputs_are_rejected(tmp_path, kind):
    data = tables()
    if kind == "duplicate_gap":
        data[figures.GAPS].append(deepcopy(data[figures.GAPS][0]))
    elif kind == "duplicate_time":
        data[figures.CURVES].append(deepcopy(data[figures.CURVES][0]))
    else:
        changed = deepcopy(data[figures.GAPS][0])
        changed["population"] = 250
        data[figures.GAPS].append(changed)
    with pytest.raises(ValueError, match="duplicate|multiple population"):
        figures.render(data, tmp_path)


def test_new_plot_uses_requested_representation_and_exports_all_declared_assets(tmp_path):
    data = tables(methods=("measure_moving",), categories=("same_peaks",))
    for rows in data.values():
        for row in rows:
            row["moving_representation_version"] = "moving_moment_source_v1"
    with pytest.raises(ValueError, match="no matched peak comparison rows"):
        figures.render(data, tmp_path / "default")
    result = figures.render(data, tmp_path, representation="moving_moment_source_v1")
    assert all((tmp_path / name).is_file() for name in result["files"])
    assert (tmp_path / "matched.pdf").stat().st_size > 1000
    assert "micro_terminal_peak_grid_bins" in (tmp_path / "matched_peak_groups.csv").read_text(encoding="utf-8")


def _capture_only(monkeypatch):
    monkeypatch.setattr(figures, "save", lambda figure, stem: plt.close(figure))


def _with_grid(data, bins):
    changed = deepcopy(data)
    for rows in changed.values():
        for row in rows:
            row["bins"] = bins
    return changed


def test_one_recorded_smoke_grid_is_readable_and_declared(tmp_path, monkeypatch):
    _capture_only(monkeypatch)
    result = figures.render(_with_grid(tables(categories=("same_peaks",)), 21), tmp_path)
    assert result["parameters"]["bins"] == 21
    assert result["grid_selection"] == "only_recorded_grid"
    assert result["methods_present"] == ["measure", "measure_moving"]


def test_formal_grid_has_priority_and_other_multigrid_inputs_require_a_selection(tmp_path, monkeypatch):
    _capture_only(monkeypatch)
    formal = tables(categories=("same_peaks",))
    coarse = _with_grid(formal, 81)
    joined = {name: [*rows, *coarse[name]] for name, rows in formal.items()}
    result = figures.render(joined, tmp_path / "preferred")
    assert result["parameters"]["bins"] == 241
    assert result["grid_selection"] == "preferred_241"
    assert result["categories"]["same_peaks"]["gap_groups"] == 2
    other = _with_grid(formal, 161)
    joined = {name: [*rows, *other[name]] for name, rows in coarse.items()}
    with pytest.raises(ValueError, match="multiple grids"):
        figures.render(joined, tmp_path / "ambiguous")
    explicit = figures.render(joined, tmp_path / "explicit", parameters={"bins": 81})
    assert explicit["parameters"]["bins"] == 81 and explicit["grid_selection"] == "explicit"


def test_moving_parameter_selection_keeps_the_fixed_reference(tmp_path, monkeypatch):
    _capture_only(monkeypatch)
    data = tables(categories=("same_peaks",))
    for rows in data.values():
        for row in rows:
            if row["opinion_method"] == "measure_moving":
                row["moving_representation_version"] = "moving_moment_source_v1"
    parameters = {"moving_representation_version": "moving_moment_source_v1",
                  "moving_supports_per_bin": 2, "moving_hk_closure": "finite_count_gaussian",
                  "moving_structure_mode": "histogram_l0"}
    result = figures.render(data, tmp_path, parameters=parameters)
    assert result["methods_present"] == ["measure", "measure_moving"]
    assert result["moving_representation_version"] == "moving_moment_source_v1"
    assert result["categories"]["same_peaks"]["gap_groups"] == 2


def test_multiple_moving_controls_are_never_silently_combined(tmp_path, monkeypatch):
    _capture_only(monkeypatch)
    data = tables(categories=("same_peaks",))
    for name, rows in data.items():
        additional = []
        for row in rows:
            if row["opinion_method"] == "measure_moving":
                extra = deepcopy(row)
                extra["moving_supports_per_bin"] = 4
                additional.append(extra)
        data[name].extend(additional)
    with pytest.raises(ValueError, match="multiple moving_supports_per_bin"):
        figures.render(data, tmp_path / "ambiguous")
    result = figures.render(data, tmp_path / "selected", parameters={"moving_supports_per_bin": 2})
    assert result["methods_present"] == ["measure", "measure_moving"]
    assert result["categories"]["same_peaks"]["gap_groups"] == 2
