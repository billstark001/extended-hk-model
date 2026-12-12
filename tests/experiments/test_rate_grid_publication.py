"""Rate and grid plots retain scientific cohorts and terminal-peak categories."""

from copy import deepcopy
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from common.io.json import fingerprint
from experiments.paper_theory.evidence.rate_grid_plots import (
    draw_numerical_controls,
    draw_recommendation,
    draw_scaling,
    peak_marker,
)


def parameters(**changes):
    result = dict(dynamics="hk", recommender="random", steepness=1, epsilon=.4, ratio=2,
                  alpha=.02, bins=241, quadrature=33, dt=1., population=500, degree=15,
                  recommendations=10, opinion_tolerance=.4, horizon=480., record_tau=.1,
                  opinion_method="measure_moving", moving_representation_version="moving_moment_v1",
                  moving_supports_per_bin=2, moving_hk_closure="finite_count_gaussian",
                  moving_structure_mode="histogram_l0")
    result.update(changes)
    return result


def recommendation_tables():
    areas, ratios = [], []
    for rule in ("hk", "deffuant"):
        for rec, exponent in (("random", 1), ("opinion_random", 4)):
            for rate, count in ((.25, 1), (2., 2), (4., 4)):
                p = parameters()
                p.update(dynamics=rule, recommender=rec, steepness=exponent, ratio=rate)
                node, edge = 10 + rate, 5 + rate
                state = dict(terminal_peak_count=count, terminal_peak_status="recorded")
                for channel, value in (("node", node), ("edge", edge)):
                    areas.append({**p, **state, "roles": "effects", "is_observed_endpoint": "True",
                                  "channel": channel, "mean_tau": value, "plateau_confirmed": str(rate != 2)})
                ratios.append({**p, **state, "delta": np.log(edge / node), "confirmed": str(rate != 2)})
    return {"mean_release.csv": areas, "recommendation.csv": ratios}


def test_recommendation_shapes_encode_peak_counts_independently_of_confirmation():
    tables = recommendation_tables()
    # A second solver and moving representation at the same coordinates must
    # never become duplicate points or alter the default selected cohort.
    for name in tuple(tables):
        fixed = deepcopy(tables[name])
        hull = deepcopy(tables[name])
        for row in fixed:
            row.update(opinion_method="measure", bins=161)
        for row in hull:
            row["moving_representation_version"] = "moving_moment_hull_v1"
        tables[name].extend([*fixed, *hull])
    fig, metadata = draw_recommendation(tables)
    assert metadata["parameters"]["bins"] == 241
    assert metadata["parameters"]["moving_representation_version"] == "moving_moment_v1"
    assert metadata["absolute_area_rows"] == 24
    marks = {line.get_marker() for line in fig.axes[0].lines if len(line.get_xdata())}
    assert {"o", "s", "^"} <= marks
    assert any(line.get_marker() == "s" and line.get_markerfacecolor() == "white"
               and len(line.get_xdata()) for line in fig.axes[0].lines)
    fig.canvas.draw()
    plt.close(fig)


def test_recommendation_rejects_unselected_physical_cohorts_and_marks_missing_peaks():
    tables = recommendation_tables()
    duplicate = deepcopy(tables["mean_release.csv"][0])
    duplicate["degree"] = 16
    tables["mean_release.csv"].append(duplicate)
    with pytest.raises(ValueError, match="select degree explicitly"):
        draw_recommendation(tables)
    assert peak_marker({}) == "X"
    assert peak_marker({"terminal_peak_count": float("nan")}) == "X"
    assert peak_marker({"terminal_peak_count": 3}) == "^"


def test_recommendation_applies_explicit_rule_law_and_scan_axis_to_all_tables():
    selected = {"dynamics": "hk", "recommender": "opinion_random", "steepness": 4, "ratio": 2.}
    fig, metadata = draw_recommendation(recommendation_tables(), parameters=selected)
    assert metadata["absolute_area_rows"] == 2 and metadata["log_area_ratio_rows"] == 1
    assert all(metadata["parameters"][key] == value for key, value in selected.items())
    assert any(len(line.get_xdata()) == 1 and line.get_xdata()[0] == 2 for line in fig.axes[0].lines)
    plt.close(fig)


@pytest.mark.parametrize("unknown", (False, True))
def test_recommendation_legend_has_three_separate_groups_on_two_rows(unknown):
    tables = recommendation_tables()
    if unknown:
        for rows in tables.values():
            for row in rows:
                row.pop("terminal_peak_count")
    fig, metadata = draw_recommendation(tables)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert metadata["legend_layout"]["rows"] == 2
    assert [legend.get_gid() for legend in fig.legends] == metadata["legend_layout"]["groups"]
    assert [len(legend.get_texts()) for legend in fig.legends] == [5, 4 if unknown else 3, 2]
    boxes = [legend.get_window_extent(renderer) for legend in fig.legends]
    assert all(left.x1 < right.x0 for left, right in zip(boxes, boxes[1:]))
    rows = []
    for legend in fig.legends:
        assert not legend.get_title().get_text()
        group_box = legend.get_window_extent(renderer)
        for text in legend.get_texts():
            text_box = text.get_window_extent(renderer)
            assert group_box.x0 <= text_box.x0 and text_box.x1 <= group_box.x1
        baselines = sorted({round(text.get_window_extent(renderer).y0, 2) for text in legend.get_texts()})
        assert len(baselines) == 2
        rows.append(baselines)
    np.testing.assert_allclose(rows, np.broadcast_to(rows[0], (3, 2)), atol=.1)
    axes_bottom = min(ax.get_tightbbox(renderer).y0 for ax in fig.axes)
    assert max(box.y1 for box in boxes) < axes_bottom
    assert all(fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1) for box in boxes)
    plt.close(fig)


def numerical_rows():
    rows = []
    for rule in ("hk", "deffuant"):
        for rec, exponent in (("opinion_random", 4), ("structure_random_l0", 4)):
            for channel in ("node", "edge"):
                for bins in (81, 161, 241):
                    p = parameters()
                    p.update(dynamics=rule, recommender=rec, steepness=exponent, bins=bins)
                    rows.append({**p, "channel": channel, "reference_bins": 321,
                                 "relative_max": bins / 10000, "mean_relative_change": bins / 20000,
                                 "terminal_peak_count": 3 if bins == 81 else 2,
                                 "reference_terminal_peak_count": 2,
                                 "peak_agreement": "different_peaks" if bins == 81 else "same_peaks"})
    return rows


def test_s3_separates_same_and_different_peak_cells_and_uses_paper_fonts():
    fig, caption, metadata = draw_numerical_controls(numerical_rows(), .4)
    assert metadata["grids"] == [81, 161, 241, 321]
    assert metadata["reference_bins"] == 321
    assert metadata["peak_groups"] == ["same_peaks", "different_peaks"]
    same = fig.axes[0].images[0].get_array()
    different = fig.axes[2].images[0].get_array()
    assert np.all(np.ma.getmaskarray(same)[0])
    assert np.all(np.ma.getmaskarray(different)[1:])
    assert np.all(np.ma.getmaskarray(same)[-1])  # no invented reference self-observation
    assert fig.axes[0].title.get_fontfamily() == ["serif"]
    assert fig.axes[0].title.get_fontsize() == 8
    assert "B=321" in caption
    fig.canvas.draw()
    plt.close(fig)


def test_s3_missing_peaks_stay_unknown_and_duplicates_fail():
    rows = numerical_rows()
    rows[0].pop("peak_agreement")
    fig, _, metadata = draw_numerical_controls(rows, .4)
    assert metadata["peak_groups"][-1] == "unknown"
    plt.close(fig)
    rows.append(deepcopy(rows[0]))
    with pytest.raises(ValueError, match="duplicate comparisons"):
        draw_numerical_controls(rows, .4)


def test_s3_does_not_merge_different_rates_even_at_nonoverlapping_grids():
    rows = numerical_rows()
    for row in rows:
        if row["bins"] == 81:
            row["ratio"] = 4
    with pytest.raises(ValueError, match="select ratio explicitly"):
        draw_numerical_controls(rows, .4)


def test_s3_shows_explicit_reference_rows_without_synthesizing_them():
    rows = numerical_rows()
    for original in [row for row in rows if row["bins"] == 241]:
        reference = {**original, "bins": 321, "is_reference": True,
                     "relative_max": 0., "mean_relative_change": 0.}
        rows.append(reference)
    fig, _, metadata = draw_numerical_controls(rows, .4)
    assert metadata["reference_bins"] == 321
    reference_values = fig.axes[0].images[0].get_array()[-1]
    assert np.all(reference_values == 0) and not np.any(np.ma.getmaskarray(reference_values))
    plt.close(fig)


def test_s3_uses_saved_smoke_reference_controls_and_honors_explicit_quadrature():
    rows = []
    for original in [row for row in numerical_rows() if row["bins"] == 241]:
        for bins, quadrature, dt in ((21, 3, 1.), (31, 3, 1.), (21, 5, 1.), (21, 3, .5)):
            rows.append({**original, "bins": bins, "quadrature": quadrature, "dt": dt,
                         "opinion_method": "measure", "reference_bins": 21,
                         "reference_quadrature": 3, "reference_dt": 1.,
                         "relative_max": quadrature / 1000})
    fig, caption, metadata = draw_numerical_controls(rows, .4)
    assert metadata["grids"] == [21, 31]
    assert metadata["parameters"]["quadrature"] == 3
    assert metadata["parameters"]["dt"] == 1
    assert metadata["default_controls"] == {"quadrature": 3, "dt": 1.}
    assert metadata["comparison_scope"] == "spatial"
    assert metadata["comparisons"] == 16
    assert "Q=3, dt=1.0" in caption
    plt.close(fig)
    fig, caption, metadata = draw_numerical_controls(rows, .4, parameters={"quadrature": 5})
    assert metadata["parameters"]["quadrature"] == 5
    assert metadata["reference_controls"]["quadrature"] == 3
    assert metadata["comparison_scope"] == "numerical_control"
    assert "Numerical-control comparisons" in caption
    assert metadata["comparisons"] == 8
    plt.close(fig)


def test_scaling_includes_alpha_008_and_reports_actual_grid_and_update_range():
    tasks, cases, comparisons = [], {}, []
    alphas = (.0025, .005, .01, .02, .04, .08)
    for rule in ("hk", "deffuant"):
        for alpha in alphas:
            p = parameters()
            p.update(dynamics=rule, recommender="opinion_random", steepness=4, alpha=alpha)
            identifier = f"{rule}_{alpha}"
            tasks.append(dict(id=identifier, kind="measure", roles=["scaling"], parameters=p, request_options={}))
            cases[identifier] = {**p, "tau": np.array([0., .1, 1., 480.]),
                                 "node_energy": np.array([.3, .2, .1, .02]) + alpha / 10,
                                 "edge_energy": np.array([.6, .3, .1, .01]) + alpha / 10}
            if alpha > min(alphas):
                for channel in ("node", "edge"):
                    comparisons.append({**p, "energy": channel + "_energy", "relative_max": alpha / 100,
                                        "initial_specification": fingerprint({})})
    bundle = SimpleNamespace(manifest={"records": {name: {} for name in cases}},
                             case=lambda task, fields: cases[task["id"]])
    data = SimpleNamespace(plan={"tasks": tasks}, bundle=bundle, rows=lambda *args: comparisons)
    fig, caption, metadata = draw_scaling(data)
    assert metadata["alphas"] == list(alphas)
    assert "B=241" in caption and "alpha=0.08" in caption
    assert max(fig.axes[1].lines[0].get_xdata()) == .08
    fig.canvas.draw()
    plt.close(fig)
    # An unselected rule/law has deliberately much greater errors. Filtering
    # must affect comparison tables as well as the paths and final metadata.
    for original in list(comparisons):
        comparisons.append({**original, "recommender": "structure_random_l0", "relative_max": 99.})
    for comparison in comparisons:
        if comparison["dynamics"] == "deffuant":
            comparison["relative_max"] = 55.
    fig, _, metadata = draw_scaling(data, parameters={"dynamics": "hk", "recommender": "opinion_random", "steepness": 4})
    assert metadata["parameters"]["dynamics"] == "hk"
    assert max(fig.axes[1].lines[0].get_ydata()) < 1
    assert not fig.axes[5].lines
    plt.close(fig)
