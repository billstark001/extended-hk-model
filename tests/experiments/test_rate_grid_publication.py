"""Rate and grid plots retain scientific cohorts and terminal-peak categories."""

from copy import deepcopy
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.text import Text

from common.io.json import fingerprint
from experiments.paper_theory.evidence.rate_grid_plots import (
    draw_numerical_controls,
    draw_recommendation,
    draw_scaling,
    peak_marker,
)
from experiments.paper_theory.scaling.analyze.comparison import scaling_rows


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
    return {"mean_release": areas, "recommendation": ratios}


@pytest.mark.parametrize("typed_flags", (False, True))
def test_recommendation_shapes_encode_peak_counts_independently_of_confirmation(typed_flags):
    tables = recommendation_tables()
    if typed_flags:
        # SQLite documents retain booleans; legacy CSV observations use strings.
        for rows in tables.values():
            for row in rows:
                for field in ("is_observed_endpoint", "plateau_confirmed", "confirmed"):
                    if field in row:
                        row[field] = row[field] == "True"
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
    duplicate = deepcopy(tables["mean_release"][0])
    duplicate["degree"] = 16
    tables["mean_release"].append(duplicate)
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
    controls = ((81, 33, 1.), (161, 33, 1.), (321, 33, 1.), (241, 9, 1.), (241, 33, .5))
    changes = (94., 4.6, .22, .005, .81)
    for rule in ("hk", "deffuant"):
        for rec, exponent in (("opinion_random", 4), ("structure_random_l0", 4)):
            for epsilon in (.2, .4, .8):
                for channel in ("node", "edge"):
                    for index, (bins, quadrature, dt) in enumerate(controls):
                        p = parameters(dynamics=rule, recommender=rec, steepness=exponent, epsilon=epsilon,
                                       bins=bins, quadrature=quadrature, dt=dt)
                        rows.append({**p, "channel": channel, "reference_bins": 241,
                                     "reference_quadrature": 33, "reference_dt": 1.,
                                     "relative_max": 99., "mean_relative_change": changes[index] * epsilon / 40,
                                     "terminal_peak_count": 3 if index in (0, 4) else 2,
                                     "reference_terminal_peak_count": 2,
                                     "request_specification": fingerprint({"dt": dt}),
                                     "initial_specification": fingerprint({}),
                                     "peak_agreement": "different_peaks" if index in (0, 4) else "same_peaks"})
    return rows


def test_s3_uses_three_confidences_and_law_blocks_with_split_area_only_panels():
    fig, caption, metadata = draw_numerical_controls(numerical_rows())
    assert metadata["confidence_radii"] == [.2, .4, .8]
    assert metadata["parameters"]["opinion_tolerance"] == .4
    assert metadata["opinion_tolerance_relation"] == "fixed R"
    assert metadata["reference_bins"] == 241
    assert metadata["law_order"] == ["Structure4", "Opinion4"]
    assert metadata["control_labels"] == ["B81", "B161", "B321", "Q9", "dt0.5"]
    assert metadata["metric"] == "mean_relative_change"
    heatmaps = [ax for ax in fig.axes if ax.images]
    assert len(heatmaps) == 12
    assert heatmaps[0].get_title(loc="left").startswith("(a1) Structure4")
    assert heatmaps[3].get_title(loc="left").startswith("(a2)")
    assert heatmaps[6].get_title(loc="left").startswith("(d1) Opinion4")
    assert [item["same_peaks"] for item in metadata["panel_labels"]] == ["a1", "b1", "c1", "d1", "e1", "f1"]
    same, different = (heatmaps[index].images[0].get_array() for index in (0, 3))
    assert np.all(np.ma.getmaskarray(same)[0])
    assert np.all(np.ma.getmaskarray(different)[1:4])
    assert all(ax.images[0].norm is heatmaps[0].images[0].norm for ax in heatmaps)
    assert max(float(ax.images[0].norm.vmax) for ax in heatmaps) < 200  # energy gap is not used
    assert [label.get_text() for label in heatmaps[0].get_yticklabels()] == metadata["control_labels"]
    assert [label.get_text() for label in heatmaps[3].get_xticklabels()] == ["HK n", "HK e", "D n", "D e"]
    assert heatmaps[0].title.get_fontfamily() == ["serif"]
    assert heatmaps[0].title.get_fontsize() == 8
    assert "Hegselmann-Krause" in caption and "reference does not occupy" in caption
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for row_index in range(4):
        titles = [next(text for text in ax.findobj(Text) if text.get_text() == ax.get_title(loc="left"))
                  for ax in heatmaps[3 * row_index:3 * row_index + 3]]
        boxes = [text.get_window_extent(renderer) for text in titles]
        assert all(left.x1 < right.x0 for left, right in zip(boxes, boxes[1:]))
    plt.close(fig)


def test_s3_keeps_matched_tolerances_across_confidences_and_reports_their_coordinates():
    rows = numerical_rows()
    for row in rows:
        row["opinion_tolerance"] = row["epsilon"]
    fig, caption, metadata = draw_numerical_controls(rows)
    assert metadata["confidence_radii"] == [.2, .4, .8]
    assert "opinion_tolerance" not in metadata["parameters"]
    assert metadata["opinion_tolerance_relation"] == "R=epsilon"
    assert metadata["opinion_tolerance_coordinates"] == [
        {"epsilon": epsilon, "opinion_tolerance": epsilon} for epsilon in (.2, .4, .8)
    ]
    assert "recommendation tolerance R=epsilon" in caption
    plt.close(fig)
    rows.append({**rows[0], "opinion_tolerance": .4})
    with pytest.raises(ValueError, match="select opinion_tolerance explicitly"):
        draw_numerical_controls(rows)
    with pytest.raises(ValueError, match="select opinion_tolerance explicitly"):
        draw_numerical_controls(rows, .2)


def test_recommendation_never_pools_tolerances_at_the_same_confidence():
    tables = recommendation_tables()
    tables["mean_release"].append({**tables["mean_release"][0], "opinion_tolerance": .8})
    with pytest.raises(ValueError, match="select opinion_tolerance explicitly"):
        draw_recommendation(tables)


@pytest.mark.parametrize("matched", (False, True))
def test_generic_recommendation_caption_uses_observed_tolerances(monkeypatch, matched):
    from experiments.paper_theory.evidence import figures

    rows = [
        {**row, "epsilon": epsilon, "opinion_tolerance": epsilon if matched else .4,
         "recommender": rec, "steepness": exponent}
        for epsilon in (.2, .4, .8) for row in recommendation_tables()["recommendation"]
        if row["recommender"] == "random" for rec, exponent in figures.KERNELS
    ]
    data = SimpleNamespace(plan={"analysis_protocol": {"confidence_radii": [.2, .4, .8]}},
                           rows=lambda name, epsilon: [row for row in rows if row["epsilon"] == epsilon])
    captions = []

    def capture(fig, output, name, caption, result):
        result.append(caption)
        plt.close(fig)

    monkeypatch.setattr(figures, "finish", capture)
    figures.recommendation(data, None, captions)
    assert ("recommendation tolerance R=epsilon" if matched else "recommendation tolerance R=0.4") in captions[0]
    assert "tolerance=.4" not in captions[0]


def test_s3_scalar_or_parameter_confidence_selects_an_explicit_subset():
    for epsilon, parameters in ((.4, None), (None, {"epsilon": .4})):
        fig, _, metadata = draw_numerical_controls(numerical_rows(), epsilon, parameters=parameters)
        assert metadata["confidence_radii"] == [.4]
        assert len([ax for ax in fig.axes if ax.images]) == 4
        plt.close(fig)
    with pytest.raises(ValueError, match="conflicting confidence"):
        draw_numerical_controls(numerical_rows(), .4, parameters={"epsilon": .2})


def test_s3_missing_peaks_stay_unclassified_with_explicit_question_marks():
    rows = numerical_rows()
    rows[0].pop("peak_agreement")
    fig, caption, metadata = draw_numerical_controls(rows)
    assert metadata["peak_groups"][-1] == "unknown"
    assert len(metadata["unknown_cells"]) == 1
    assert metadata["unknown_cells"][0]["area_change_percent"] is not None
    assert sum(text.get_text() == "?" for ax in fig.axes for text in ax.texts) == 2
    assert "? explicitly marks unavailable peak counts" in caption
    plt.close(fig)
    rows.append(deepcopy(rows[0]))
    with pytest.raises(ValueError, match="duplicate comparisons"):
        draw_numerical_controls(rows)


def test_s3_rejects_different_rates_or_initial_laws_instead_of_pooling():
    for identity in ("ratio", "initial_specification"):
        rows = numerical_rows()
        for row in rows:
            if row["bins"] == 81:
                row[identity] = 4 if identity == "ratio" else "different-initial-law"
        with pytest.raises(ValueError, match=f"select {identity} explicitly"):
            draw_numerical_controls(rows)


def test_s3_omits_reference_self_rows_and_preserves_actual_zero_controls():
    rows = numerical_rows()
    for original in [row for row in rows if row["bins"] == 321]:
        rows.append({**original, "bins": 241, "quadrature": 33, "dt": 1., "is_reference": True,
                     "relative_max": 0., "mean_relative_change": 0.})
    rows[0]["mean_relative_change"] = 0.
    fig, _, metadata = draw_numerical_controls(rows)
    assert metadata["reference_rows_omitted"] == 24
    assert metadata["control_labels"] == ["B81", "B161", "B321", "Q9", "dt0.5"]
    assert "B241" not in metadata["control_labels"]
    assert metadata["color_scale"] == "log_positive"
    assert any(text.get_text() == "0" for ax in fig.axes for text in ax.texts)
    assert any(ax.patches for ax in fig.axes)
    fig.canvas.draw()
    plt.close(fig)


def test_s3_retains_smoke_quadrature_and_step_controls_from_its_declared_reference():
    rows = []
    for original in [row for row in numerical_rows() if row["bins"] == 321 and row["epsilon"] == .4]:
        for bins, quadrature, dt in ((21, 3, 1.), (31, 3, 1.), (21, 5, 1.), (21, 3, .5)):
            rows.append({**original, "bins": bins, "quadrature": quadrature, "dt": dt,
                         "opinion_method": "measure", "reference_bins": 21,
                         "reference_quadrature": 3, "reference_dt": 1.,
                         "request_specification": fingerprint({"dt": dt}),
                         "mean_relative_change": quadrature / 1000})
    fig, caption, metadata = draw_numerical_controls(rows)
    assert metadata["reference_bins"] == 21
    assert metadata["reference_controls"] == {"quadrature": 3, "dt": 1.}
    assert metadata["confidence_radii"] == [.4]
    assert metadata["control_labels"] == ["B31", "Q5", "dt0.5"]
    assert metadata["comparisons"] == 24
    assert "Q=3, dt=1" in caption
    plt.close(fig)
    fig, _, metadata = draw_numerical_controls(rows, parameters={"quadrature": 5})
    assert metadata["parameters"]["quadrature"] == 5
    assert metadata["control_labels"] == ["Q5"]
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


def test_scaling_matches_tolerance_to_confidence_without_importing_other_widths():
    tasks, cases, comparisons = [], {}, []
    for rule in ("hk", "deffuant"):
        for epsilon in (.2, .4, .8):
            for alpha in (.0025, .02):
                p = parameters(dynamics=rule, recommender="opinion_random", steepness=4,
                               epsilon=epsilon, opinion_tolerance=epsilon, alpha=alpha)
                identifier = f"{rule}_{epsilon}_{alpha}"
                tasks.append(dict(id=identifier, kind="measure", roles=["scaling"], parameters=p, request_options={}))
                cases[identifier] = {**p, "tau": np.array([0., 1., 480.]),
                                     "node_energy": np.array([.3, .1, .02]),
                                     "edge_energy": np.array([.6, .1, .01])}
                for channel in ("node", "edge"):
                    comparison = {**p, "energy": channel + "_energy", "relative_max": alpha / 100,
                                  "initial_specification": fingerprint({})}
                    comparisons.extend([comparison, {**comparison, "opinion_tolerance": .9, "relative_max": 99.}])
    bundle = SimpleNamespace(manifest={"records": {name: {} for name in cases}},
                             case=lambda task, fields: cases[task["id"]])
    data = SimpleNamespace(plan={"tasks": tasks}, bundle=bundle, rows=lambda *args: comparisons)
    fig, caption, metadata = draw_scaling(data)
    assert metadata["confidence_radii"] == [.2, .4, .8]
    assert metadata["opinion_tolerance_relation"] == "R=epsilon"
    assert "opinion_tolerance" not in metadata["parameters"]
    assert "recommendation tolerance R=epsilon" in caption
    assert all(max(line.get_ydata(), default=0) < 1 for line in fig.axes[1].lines)
    plt.close(fig)


def test_scaling_keeps_early_stopped_comparisons_without_mixing_requested_windows():
    tasks, cases = [], {}
    alphas = (.0025, .005, .01, .02, .04, .08)
    for rule in ("hk", "deffuant"):
        for epsilon in (.2, .4, .8):
            for alpha in alphas:
                p = parameters(dynamics=rule, recommender="opinion_random", steepness=4,
                               epsilon=epsilon, opinion_tolerance=epsilon, alpha=alpha)
                identifier = f"{rule}_{epsilon}_{alpha}"
                tasks.append(dict(id=identifier, kind="measure", roles=["scaling"],
                                  parameters=p, request_options={}))
                cases[identifier] = {**p, "r": p["ratio"], "source": identifier + ".npz",
                    "initial_specification": fingerprint({}),
                    "tau": np.array([0., 1., 160 + alpha * 100]),
                    "node_energy": np.array([.3, .1, .02]) + alpha / 10,
                    "edge_energy": np.array([.6, .1, .01]) + alpha / 10}
    comparisons = scaling_rows(cases.values())
    assert len(comparisons) == 60
    assert {row["horizon"] for row in comparisons} == {480.}
    assert all(row["comparison_horizon_tau"] == row["reference_observed_horizon_tau"] == 160.25
               and row["observed_horizon_tau"] < row["horizon"] for row in comparisons)
    # A different planned window has the same physical/numerical coordinates
    # and a large error. Its observed endpoints must not let it enter this plot.
    comparisons.extend({**row, "horizon": 120., "relative_max": 99.}
                       for row in list(comparisons))
    bundle = SimpleNamespace(manifest={"records": {name: {} for name in cases}},
                             case=lambda task, fields: cases[task["id"]])
    data = SimpleNamespace(plan={"tasks": tasks}, bundle=bundle, rows=lambda *args: comparisons)
    fig, _, metadata = draw_scaling(data)
    assert metadata["parameters"]["horizon"] == 480.
    assert metadata["comparison_rows"] == 60
    for axis in (fig.axes[index] for index in (1, 3, 5, 7)):
        assert len(axis.lines) == 3
        assert all(list(line.get_xdata()) == list(alphas[1:]) for line in axis.lines)
        assert all(np.isfinite(line.get_ydata()).all() and max(line.get_ydata()) < 100
                   for line in axis.lines)
    plt.close(fig)
