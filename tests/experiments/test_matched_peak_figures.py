"""Matched publication plots keep method-specific terminal-peak cohorts separate."""

from copy import deepcopy

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from experiments.paper_theory.evidence import matched_figures as figures


def tables(*, methods=("measure", "measure_moving"), categories=figures.CATEGORIES):
    curves, areas = [], []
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
            areas.append({**metadata, "plateau_reference": "own_endpoint",
                          "node_mean": .12, "node_lower": .1, "node_upper": .14, "pair_node_mean": .13,
                          "edge_mean": .06, "edge_lower": .04, "edge_upper": .08, "pair_edge_mean": .05})
            for channel in ("node", "edge"):
                for tau, energy in ((0., .1), (1., .06), (480., .01)):
                    curves.append({**metadata, "channel": channel, "tau": tau,
                                   "mean": energy, "lower": energy * .9, "upper": energy * 1.1,
                                   "pair": energy * .8})
    return {figures.CURVES: curves, figures.AREAS: areas}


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
    assert all(result["categories"][category]["area_groups"] == 2 for category in figures.CATEGORIES)
    assert len(saved["matched"].axes) == 4
    same = saved["matched"].axes[0]
    assert {line.get_marker() for line in same.lines} >= {"x", "+"}
    notes = [text.get_text() for axis in saved["matched_same_peaks"].axes for text in axis.texts]
    assert any("F=1/8" in text and "M=1/8" in text for text in notes)
    assert "piecewise-uniform cell distribution" in result["caption"]


def test_missing_method_and_empty_category_are_explicit_without_fake_points(tmp_path, monkeypatch):
    saved = {}
    monkeypatch.setattr(figures, "save", lambda figure, stem: (saved.update({stem.name: figure}), plt.close(figure)))
    result = figures.render(tables(methods=("measure_moving",), categories=("same_peaks",)), tmp_path)
    assert result["methods_missing"] == ["measure"]
    assert result["categories"]["different_peaks"]["area_groups"] == 0
    different = saved["matched"].axes[1]
    assert not different.lines
    assert any("No processes" in text.get_text() for text in different.texts)
    assert "matched_unknown" not in saved


def test_single_process_mean_is_visible_when_its_interval_is_unavailable(tmp_path, monkeypatch):
    data = tables(methods=("measure_moving",), categories=("same_peaks",))
    for row in data[figures.AREAS]:
        for key in ("node_lower", "node_upper", "edge_lower", "edge_upper"):
            row[key] = ""
    saved = {}
    monkeypatch.setattr(figures, "save", lambda figure, stem: (saved.update({stem.name: figure}), plt.close(figure)))
    figures.render(data, tmp_path)
    panel = saved["matched"].axes[0]
    assert {line.get_marker() for line in panel.lines} >= {"o", "+"}
    assert not panel.collections


@pytest.mark.parametrize("kind", ("duplicate_area", "duplicate_time", "mixed_population"))
def test_ambiguous_scientific_inputs_are_rejected(tmp_path, kind):
    data = tables()
    if kind == "duplicate_area":
        data[figures.AREAS].append(deepcopy(data[figures.AREAS][0]))
    elif kind == "duplicate_time":
        data[figures.CURVES].append(deepcopy(data[figures.CURVES][0]))
    else:
        changed = deepcopy(data[figures.AREAS][0])
        changed["population"] = 250
        data[figures.AREAS].append(changed)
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
    assert result["categories"]["same_peaks"]["area_groups"] == 2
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
    assert result["categories"]["same_peaks"]["area_groups"] == 2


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
    assert result["categories"]["same_peaks"]["area_groups"] == 2
