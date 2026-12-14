"""Matched manuscript plots retain complete conditional microscopic cohorts."""

from copy import deepcopy

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from common.experiments.artifacts import ArtifactStage
from common.io.tables import csv_rows
from common.storage.documents import DocumentStore
from experiments.paper_theory.evidence import matched_figures as figures
from experiments.paper_theory.evidence.rate_grid_plots import field
from experiments.paper_theory.evidence.solver_observations import method_identity


def tables(*, methods=("measure", "measure_moving"), processes=8):
    curves, areas = [], []
    for method in methods:
        for rule in figures.RULES:
            for initial in (0, 1):
                for law, steepness in (figures.KERNELS[i] for i in (0, 2, 4)):
                    metadata = {
                        "dynamics": rule, "recommender": law, "steepness": steepness,
                        "epsilon": .4, "bins": 241, "quadrature": 33, "population": 500,
                        "alpha": .02, "ratio": 2., "dt": 1., "horizon": 480., "degree": 15,
                        "recommendations": 10, "opinion_tolerance": .4, "record_tau": .1,
                        "opinion_method": method, "initial": initial, "processes": processes,
                        "producer_cohort": "cohort_" + method, "micro_producer": "micro-binary",
                        "pair_producer": "pair-" + method,
                    }
                    if method == "measure_moving":
                        metadata.update(moving_representation_version="moving_moment_v1", moving_supports_per_bin=2,
                                        moving_hk_closure="finite_count_gaussian", moving_structure_mode="histogram_l0")
                    areas.append({
                        **metadata, "initial_hash": f"{rule}-{initial}-hash",
                        "process_seeds": ",".join(map(str, range(processes))),
                        "plateau_reference": "own_endpoint", "node_mean": 12., "node_lower": 10., "node_upper": 14.,
                        "edge_mean": 6., "edge_lower": 4., "edge_upper": 8.,
                        "pair_node_mean": 9. if method == "measure" else 11.,
                        "pair_edge_mean": 3. if method == "measure" else 5.,
                        "micro_plateau_confirmed": False, "pair_plateau_confirmed": True,
                    })
                    for channel in ("node", "edge"):
                        for tau, energy in ((0., .1), (1., .06), (480., .01)):
                            curves.append({**metadata, "channel": channel, "tau": tau,
                                           "mean": energy, "lower": energy * .9, "upper": energy * 1.1,
                                           "pair": energy * (.8 if method == "measure" else .9),
                                           "confidence_level": .95})
    return {figures.CURVES: curves, figures.AREAS: areas}


def capture(monkeypatch):
    saved = {}

    def keep(figure, stem):
        saved[stem.name] = figure
        plt.close(figure)

    monkeypatch.setattr(figures, "save", keep)
    return saved


def test_manuscript_layout_has_eight_raw_energy_and_two_area_panels(tmp_path, monkeypatch):
    saved = capture(monkeypatch)
    result = figures.render(tables(), tmp_path)
    assert set(saved) == {"matched"}
    panels = saved["matched"].axes
    assert len(panels) == 10
    assert [axis.get_title(loc="left") for axis in panels] == [
        "(a1) HK / 0", "(b1) HK / 1", "(c1) Deffuant / 0", "(d1) Deffuant / 1",
        "(a2)", "(b2)", "(c2)", "(d2)", "(e) Node relaxation time", "(f) Edge relaxation time",
    ]
    assert panels[0].get_shared_y_axes().joined(panels[0], panels[1])
    assert not panels[0].get_shared_y_axes().joined(panels[0], panels[2])
    assert panels[8].get_subplotspec().colspan.start == 0
    assert panels[8].get_subplotspec().colspan.stop == 2
    assert panels[9].get_subplotspec().colspan.start == 2
    assert panels[9].get_subplotspec().colspan.stop == 4
    legend = [text.get_text() for text in saved["matched"].legends[0].get_texts()]
    assert legend == ["Random", "Opinion4", "Structure4", "Microscopic", "Fixed-grid", "Moving-support",
                      "Initial 0", "Initial 1", "HK (filled)", "Deffuant (hollow)"]
    assert result["methods_present"] == ["measure", "measure_moving"]
    assert result["methods_missing"] == [] and not result["peak_stratification"]
    assert len(result["microscopic_source_groups"]) == 12
    assert all(source["processes"] == 8 for source in result["microscopic_source_groups"])
    assert "categories" not in result and "metric" not in result


def test_raw_energy_curves_share_one_microscopic_band_without_changing_values(tmp_path, monkeypatch):
    data, saved = tables(), capture(monkeypatch)
    original = deepcopy(data)
    figures.render(data, tmp_path)
    for panel in saved["matched"].axes[:8]:
        assert len(panel.lines) == 9 and len(panel.collections) == 3
        for start in (0, 3, 6):
            for offset, factor, style in ((0, 1., "-"), (1, .8, "--"), (2, .9, "-.")):
                line = panel.lines[start + offset]
                np.testing.assert_allclose(line.get_ydata(), np.array([.1, .06, .01]) * factor)
                assert line.get_linestyle() == style
        for band in panel.collections:
            values = band.get_paths()[0].vertices[:, 1]
            assert values.min() == pytest.approx(.009) and values.max() == pytest.approx(.11)
    assert data == original


def test_release_areas_are_micro_points_with_ci_and_two_deterministic_predictions(tmp_path, monkeypatch):
    data, saved = tables(), capture(monkeypatch)
    for row in data[figures.AREAS]:
        row.update(node_release_clock_relative_change=99., relative_mean_absolute_gap=.88)
    result = figures.render(data, tmp_path)
    for index, expected, bounds in ((8, (12., 9., 11.), [10., 14.]), (9, (6., 3., 5.), [4., 8.])):
        panel = saved["matched"].axes[index]
        assert "%" not in panel.get_ylabel()
        assert len(panel.lines) == 36 and len(panel.collections) == 12
        for start in range(0, len(panel.lines), 3):
            assert [float(line.get_ydata()[0]) for line in panel.lines[start:start + 3]] == list(expected)
            assert [line.get_marker() for line in panel.lines[start + 1:start + 3]] == ["x", "+"]
        for collection in panel.collections:
            np.testing.assert_allclose(collection.get_segments()[0][:, 1], bounds)
    exported = list(csv_rows(tmp_path / result["area_data_table"]))
    assert len(exported) == 24
    assert all(float(row["node_mean"]) == 12. and float(row["edge_mean"]) == 6. for row in exported)
    assert all(row["initial_hash"] and row["process_seeds"] and row["pair_producer"] for row in exported)
    assert result["units"] == "tau" and result["display_scale"] == 1.
    assert result["quantity"] == "restricted_residual_energy_area"
    assert "not prediction-error measures" in result["caption"]
    assert "No processes are separated by terminal peak count" in result["caption"]


def test_nullable_fixed_method_survives_typed_table_roundtrip(tmp_path, monkeypatch):
    original = tables()
    for rows in original.values():
        for row in rows:
            if row["opinion_method"] == "measure":
                row.pop("opinion_method")
    with DocumentStore(tmp_path / "observations.sqlite") as store:
        stage = ArtifactStage(store)
        for name, rows in original.items():
            stage.write(name, rows)
        restored = {name: list(stage.rows(name)) for name in original}
    fixed = restored[figures.AREAS][0]
    assert fixed["opinion_method"] is None
    assert field(fixed, "opinion_method") == "measure"
    assert method_identity(fixed) == method_identity({"opinion_method": "measure"})
    saved = capture(monkeypatch)
    result = figures.render(restored, tmp_path / "figures")
    assert result["methods_present"] == ["measure", "measure_moving"]
    assert len(saved["matched"].axes[0].lines) == 9
    exported = list(csv_rows(tmp_path / "figures" / result["area_data_table"]))
    assert {row["opinion_method"] for row in exported} == {"measure", "measure_moving"}


def test_empty_csv_method_uses_the_declared_fixed_solver_default():
    row = {"opinion_method": "", "moving_representation_version": ""}
    assert field(row, "opinion_method") == "measure"
    assert method_identity(row) == method_identity({})


def test_single_source_schema_without_composition_producers_is_readable(tmp_path, monkeypatch):
    data, saved = tables(), capture(monkeypatch)
    for rows in data.values():
        for row in rows:
            for name in figures.PRODUCERS:
                row.pop(name)
            # Nullable document unions and sparse single-source records express
            # the same undeclared producer; neither supplies an invented ID.
            if row["opinion_method"] == "measure_moving":
                row["micro_producer"] = None
    result = figures.render(data, tmp_path)
    assert result["methods_present"] == ["measure", "measure_moving"]
    assert len(saved["matched"].axes[0].lines) == 9
    assert all("micro_producer" not in source for source in result["microscopic_source_groups"])


def test_missing_method_and_single_process_interval_remain_explicit(tmp_path, monkeypatch):
    data, saved = tables(methods=("measure_moving",), processes=1), capture(monkeypatch)
    for row in data[figures.AREAS]:
        row.update(node_lower=None, node_upper=None, edge_lower=None, edge_upper=None)
    result = figures.render(data, tmp_path)
    assert result["methods_missing"] == ["measure"]
    assert len(saved["matched"].axes[0].lines) == 6
    assert not saved["matched"].axes[8].collections
    assert {line.get_marker() for line in saved["matched"].axes[8].lines} >= {"o", "s", "+"}


@pytest.mark.parametrize("source_field", ("initial_hash", "process_seeds", "micro_producer"))
def test_different_microscopic_sources_cannot_be_deduplicated(tmp_path, source_field):
    data = tables()
    for row in data[figures.AREAS]:
        if row["opinion_method"] == "measure_moving":
            row[source_field] += "-changed"
    if source_field == "micro_producer":
        for row in data[figures.CURVES]:
            if row["opinion_method"] == "measure_moving":
                row[source_field] += "-changed"
    with pytest.raises(ValueError, match="same complete microscopic source"):
        figures.render(data, tmp_path)


@pytest.mark.parametrize("column", ("mean", "lower", "upper", "tau"))
def test_shared_sources_with_different_microscopic_curves_are_rejected(tmp_path, column):
    data = tables()
    row = next(row for row in data[figures.CURVES] if row["opinion_method"] == "measure_moving" and row["tau"] == 1.)
    row[column] += .0001
    with pytest.raises(ValueError, match="microscopic means, bands and time grids differ"):
        figures.render(data, tmp_path)


@pytest.mark.parametrize("column", figures.MICRO_AREAS)
def test_shared_sources_with_different_microscopic_area_statistics_are_rejected(tmp_path, column):
    data = tables()
    row = next(row for row in data[figures.AREAS] if row["opinion_method"] == "measure_moving")
    row[column] += .01
    with pytest.raises(ValueError, match="microscopic release-area means and intervals differ"):
        figures.render(data, tmp_path)


@pytest.mark.parametrize("key,value", (("pair_producer", "other-pair"), ("producer_cohort", "other-cohort"),
                                       ("initial", 9), ("steepness", 2.)))
def test_curve_area_join_requires_full_physics_initial_and_producer_identity(tmp_path, key, value):
    data = tables()
    data[figures.AREAS][0][key] = value
    with pytest.raises(ValueError, match="exact physical/method/producer"):
        figures.render(data, tmp_path)


@pytest.mark.parametrize("lower,upper", ((20., 10.), (10., None)))
def test_invalid_release_area_intervals_are_rejected(tmp_path, lower, upper):
    data = tables()
    data[figures.AREAS][0].update(node_lower=lower, node_upper=upper)
    with pytest.raises(ValueError, match="paired finite bounds in increasing order"):
        figures.render(data, tmp_path)


def test_signed_residual_areas_and_bounds_remain_visible_without_clipping(tmp_path, monkeypatch):
    data, saved = tables(), capture(monkeypatch)
    for row in data[figures.AREAS]:
        row.update(node_mean=-2., node_lower=-3., node_upper=-1., pair_node_mean=-4.)
    figures.render(data, tmp_path)
    panel = saved["matched"].axes[8]
    assert panel.get_yscale() == "symlog"
    assert panel.lines[0].get_ydata()[0] == -2.
    assert panel.lines[1].get_ydata()[0] == -4.
    np.testing.assert_allclose(panel.collections[0].get_segments()[0][:, 1], [-3., -1.])
    assert panel.get_ylim()[0] < -4.


def test_only_own_endpoint_statistics_supply_formal_area_points(tmp_path, monkeypatch):
    data, saved = tables(), capture(monkeypatch)
    data[figures.AREAS].extend([dict(row, plateau_reference="fixed_pair_endpoint", node_mean=999.)
                               for row in data[figures.AREAS]])
    result = figures.render(data, tmp_path)
    assert result["area_rows"] == 24
    assert saved["matched"].axes[8].lines[0].get_ydata()[0] == 12.


@pytest.mark.parametrize("kind", ("duplicate_area", "duplicate_time", "mixed_population", "missing_area"))
def test_ambiguous_scientific_inputs_are_rejected(tmp_path, kind):
    data = tables()
    if kind == "duplicate_area":
        data[figures.AREAS].append(deepcopy(data[figures.AREAS][0]))
    elif kind == "duplicate_time":
        data[figures.CURVES].append(deepcopy(data[figures.CURVES][0]))
    elif kind == "mixed_population":
        changed = deepcopy(data[figures.AREAS][0])
        changed["population"] = 250
        data[figures.AREAS].append(changed)
    else:
        data[figures.AREAS].pop(0)
    with pytest.raises(ValueError, match="duplicate|multiple population|exact physical/method/producer"):
        figures.render(data, tmp_path)


def _with_grid(data, bins):
    changed = deepcopy(data)
    for rows in changed.values():
        for row in rows:
            row["bins"] = bins
    return changed


def test_formal_grid_priority_and_single_grid_smoke_cohort(tmp_path, monkeypatch):
    capture(monkeypatch)
    formal = tables()
    coarse = _with_grid(formal, 81)
    joined = {name: [*rows, *coarse[name]] for name, rows in formal.items()}
    result = figures.render(joined, tmp_path / "preferred")
    assert result["parameters"]["bins"] == 241 and result["grid_selection"] == "preferred_241"
    result = figures.render(_with_grid(formal, 21), tmp_path / "smoke")
    assert result["parameters"]["bins"] == 21 and result["grid_selection"] == "only_recorded_grid"
    other = _with_grid(formal, 161)
    joined = {name: [*rows, *other[name]] for name, rows in coarse.items()}
    with pytest.raises(ValueError, match="multiple grids"):
        figures.render(joined, tmp_path / "ambiguous")
    result = figures.render(joined, tmp_path / "explicit", parameters={"bins": 81})
    assert result["parameters"]["bins"] == 81 and result["grid_selection"] == "explicit"


def test_moving_control_selection_retains_fixed_reference(tmp_path, monkeypatch):
    capture(monkeypatch)
    data = tables()
    for rows in data.values():
        for row in rows:
            if row["opinion_method"] == "measure_moving":
                row["moving_representation_version"] = "moving_moment_source_v1"
    for name, rows in data.items():
        data[name].extend([dict(row, moving_supports_per_bin=4) for row in rows
                           if row["opinion_method"] == "measure_moving"])
    with pytest.raises(ValueError, match="multiple moving_supports_per_bin"):
        figures.render(data, tmp_path / "ambiguous", representation="moving_moment_source_v1")
    result = figures.render(data, tmp_path / "selected", parameters={"moving_supports_per_bin": 2,
                              "moving_representation_version": "moving_moment_source_v1"})
    assert result["methods_present"] == ["measure", "measure_moving"]
    assert result["moving_representation_version"] == "moving_moment_source_v1"


def test_actual_save_exports_only_the_declared_manuscript_assets(tmp_path):
    result = figures.render(tables(), tmp_path)
    assert all((tmp_path / name).is_file() for name in result["files"])
    assert (tmp_path / "matched.pdf").stat().st_size > 1000
    assert not list(tmp_path.glob("matched_*peaks*"))
    assert "initial_hash" in (tmp_path / "matched_release_areas.csv").read_text(encoding="utf-8")
