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


def numerical_rows(*, window_policy="pair_max_last_value"):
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
                                     "relative_max": 99., "mean_relative_change": 99.,
                                     "relative_mean_absolute_gap": changes[index] * epsilon / 40,
                                     "integrated_absolute_gap": 2 * changes[index] * epsilon / 40,
                                     "comparison_horizon_tau": 159.8, "coverage_status": "complete",
                                     "window_policy": window_policy, "observed_coverage_status": "complete",
                                     "observed_horizon_tau": 159.8, "reference_observed_horizon_tau": 159.8,
                                     "held_duration_tau": 0., "reference_held_duration_tau": 0.,
                                     "terminal_peak_count": 3 if index in (0, 4) else 2,
                                     "reference_terminal_peak_count": 2,
                                     "request_specification": fingerprint({"dt": dt}),
                                     "initial_specification": fingerprint({}),
                                     "peak_agreement": "different_peaks" if index in (0, 4) else "same_peaks"})
    return rows


def test_fixed_grid_quadrature_is_not_limited_to_hk():
    rows = numerical_rows()
    for row in rows:
        row["opinion_method"] = "measure"
    fig, caption, _ = draw_numerical_controls(rows)
    assert "Gauss-Hermite" in caption and "HK only" not in caption
    plt.close(fig)


def test_s3_uses_three_confidences_and_law_blocks_with_combined_area_panels():
    fig, caption, metadata = draw_numerical_controls(numerical_rows())
    assert "Gauss-Hermite" in caption and "HK only" in caption
    assert metadata["confidence_radii"] == [.2, .4, .8]
    assert metadata["parameters"]["opinion_tolerance"] == .4
    assert metadata["opinion_tolerance_relation"] == "fixed R"
    assert metadata["reference_bins"] == 241
    assert metadata["law_order"] == ["Structure4", "Opinion4"]
    assert metadata["control_labels"] == ["B81", "B161", "B321", "Q9", "dt0.5"]
    assert metadata["metric"] == "relative_mean_absolute_gap"
    assert metadata["metric_units"] == "percent" and metadata["display_scale"] == 100.
    assert metadata["comparison_horizon_tau"] is None
    assert metadata["window_policy"] == "pair_max_last_value"
    assert metadata["comparison_horizons_tau"] == [159.8]
    heatmaps = [ax for ax in fig.axes if ax.images]
    assert len(heatmaps) == 6
    assert heatmaps[0].get_title(loc="left").startswith("(a) Structure4")
    assert heatmaps[3].get_title(loc="left").startswith("(d) Opinion4")
    assert [item["panel"] for item in metadata["panel_labels"]] == list("abcdef")
    assert metadata["panel_layout"] == "combined_peak_categories"
    same = heatmaps[0].images[0].get_array()
    assert np.all(np.ma.getmaskarray(same)[0])
    assert not np.ma.getmaskarray(same)[1:4].any()
    different = [patch for patch in heatmaps[0].patches if patch.get_gid() == "different-peaks"]
    assert len(different) == 8
    assert all(ax.images[0].norm is heatmaps[0].images[0].norm for ax in heatmaps)
    assert max(float(ax.images[0].norm.vmax) for ax in heatmaps) == pytest.approx(9.2)
    assert [label.get_text() for label in heatmaps[0].get_yticklabels()] == metadata["control_labels"]
    assert [label.get_text() for label in heatmaps[3].get_xticklabels()] == ["HK n", "HK e", "D n", "D e"]
    assert heatmaps[0].title.get_fontfamily() == ["serif"]
    assert heatmaps[0].title.get_fontsize() == 8
    assert "Hegselmann-Krause" in caption and "reference does not occupy" in caption
    assert "fixed purple category color" in caption
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for row_index in range(2):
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
        assert len([ax for ax in fig.axes if ax.images]) == 2
        plt.close(fig)
    with pytest.raises(ValueError, match="conflicting confidence"):
        draw_numerical_controls(numerical_rows(), .4, parameters={"epsilon": .2})


def test_s3_missing_peaks_stay_unclassified_with_explicit_question_marks():
    rows = numerical_rows()
    rows[0].pop("peak_agreement")
    fig, caption, metadata = draw_numerical_controls(rows)
    assert metadata["peak_groups"][-1] == "unknown"
    assert len(metadata["unknown_cells"]) == 1
    assert metadata["unknown_cells"][0]["display_value"] is not None
    assert sum(text.get_text() == "?" for ax in fig.axes for text in ax.texts) == 1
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
                     "relative_max": 0., "relative_mean_absolute_gap": 0., "integrated_absolute_gap": 0.})
    next(row for row in rows if row["peak_agreement"] == "same_peaks")["relative_mean_absolute_gap"] = 0.
    fig, _, metadata = draw_numerical_controls(rows)
    assert metadata["reference_rows_omitted"] == 24
    assert metadata["control_labels"] == ["B81", "B161", "B321", "Q9", "dt0.5"]
    assert "B241" not in metadata["control_labels"]
    assert metadata["color_scale"] == "log_positive"
    assert any(text.get_text() == "0" for ax in fig.axes for text in ax.texts)
    assert any(patch.get_gid() == "same-peaks-zero" for ax in fig.axes for patch in ax.patches)
    fig.canvas.draw()
    plt.close(fig)


def test_s3_peak_disagreement_and_unknown_values_do_not_set_the_gradient_scale():
    from matplotlib.colors import to_rgba

    rows = numerical_rows()
    for index, row in enumerate(rows):
        if row["peak_agreement"] == "different_peaks":
            row["relative_mean_absolute_gap"] = 1e6 * (index + 1)
    # An unavailable count remains unknown even if its area change is enormous.
    rows[0].update(peak_agreement="unknown", relative_mean_absolute_gap=1e12)
    fig, caption, metadata = draw_numerical_controls(rows)
    assert metadata["color_scale_scope"] == "same_peaks"
    assert metadata["color_max"] == pytest.approx(9.2)
    assert metadata["color_min"] == pytest.approx(.0025)
    assert metadata["same_peak_finite_comparisons"] == 72
    assert metadata["different_peak_comparisons"] == 47
    colors = [patch.get_facecolor() for ax in fig.axes for patch in ax.patches
              if patch.get_gid() == "different-peaks"]
    assert len(colors) == 47
    np.testing.assert_allclose(colors, np.broadcast_to(to_rgba(metadata["different_peak_color"]), (47, 4)))
    assert sum(text.get_text() == "?" for ax in fig.axes for text in ax.texts) == 1
    assert "only positive complete same-peak energy gaps" in caption
    assert any(text.get_text() == "Different peak counts" for legend in fig.legends for text in legend.get_texts())
    plt.close(fig)


@pytest.mark.parametrize("category", ("different_peaks", "unknown"))
def test_s3_omits_numerical_colorbar_without_finite_same_peak_values(category):
    rows = numerical_rows()
    for row in rows:
        row["peak_agreement"] = category
    fig, caption, metadata = draw_numerical_controls(rows)
    assert metadata["color_scale"] == "no_same_peak_values"
    assert metadata["color_min"] is None and metadata["color_max"] is None
    assert metadata["same_peak_finite_comparisons"] == 0
    assert len(fig.axes) == 6  # no numerical colorbar describes categorical cells
    assert "no numerical colorbar is shown" in caption
    plt.close(fig)


def test_s3_energy_metrics_keep_calculation_values_separate_from_display_units():
    rows = numerical_rows()
    normalized, caption, metadata = draw_numerical_controls(rows)
    assert metadata["metric_units"] == "percent" and metadata["display_scale"] == 100.
    assert metadata["coverage"] == {"complete": 120, "insufficient_time_coverage": 0}
    assert "No terminal plateau is subtracted" in caption
    raw, raw_caption, raw_metadata = draw_numerical_controls(rows, comparison_metric="integrated_absolute_gap")
    assert raw_metadata["metric"] == "integrated_absolute_gap"
    assert raw_metadata["metric_units"] == "energy_times_scaled_time" and raw_metadata["display_scale"] == 1.
    assert raw_metadata["color_max"] == pytest.approx(metadata["color_max"] * .02)
    assert "without normalization or a factor of 100" in raw_caption
    assert any(ax.get_ylabel() == "Integrated energy gap, same peaks" for ax in raw.axes)
    first = raw_metadata["coverage_rows"][0]
    assert first["metric_value"] == first["display_value"] == rows[0]["integrated_absolute_gap"]
    plt.close(normalized)
    plt.close(raw)


def test_s3_incomplete_fixed_window_keeps_six_panels_without_inventing_values():
    rows = numerical_rows(window_policy="common_observed")
    for row in rows:
        row.update(comparison_horizon_tau=480., coverage_status="insufficient_time_coverage",
                   observed_coverage_status="insufficient_time_coverage",
                   relative_mean_absolute_gap=np.nan, integrated_absolute_gap=np.nan)
    rows[0]["peak_agreement"] = "unknown"
    fig, caption, metadata = draw_numerical_controls(rows, comparison_horizon=480., window_policy="common_observed")
    assert len(fig.axes) == 6
    assert metadata["coverage"] == {"complete": 0, "insufficient_time_coverage": 120}
    assert len(metadata["coverage_rows"]) == 120
    assert metadata["different_peak_comparisons"] == 47  # categories survive missing time coverage
    assert metadata["same_peak_finite_comparisons"] == 0 and metadata["color_max"] is None
    assert all(row["display_value"] is None for row in metadata["coverage_rows"])
    assert sum(patch.get_gid() == "insufficient-time-coverage" for ax in fig.axes for patch in ax.patches) == 120
    assert sum(text.get_text() == "—?" for ax in fig.axes for text in ax.texts) == 1
    assert not any(patch.get_gid() == "different-peaks" for ax in fig.axes for patch in ax.patches)
    assert "no smaller window or extrapolated tail replaces T" in caption
    assert "not its state at T" in caption
    assert metadata["peak_count_time_basis"] == "each_recorded_endpoint_not_comparison_horizon"
    fig.canvas.draw()
    plt.close(fig)


def test_s3_incomplete_and_undefined_values_stay_outside_the_same_peak_gradient():
    rows = numerical_rows(window_policy="common_observed")
    rows[1].update(coverage_status="insufficient_time_coverage", observed_coverage_status="insufficient_time_coverage",
                   relative_mean_absolute_gap=1e20)
    rows[2].update(relative_mean_absolute_gap=np.nan, normalization_status="nonpositive_reference_initial_energy")
    fig, _, metadata = draw_numerical_controls(rows, window_policy="common_observed")
    assert metadata["color_max"] == pytest.approx(9.2)
    assert metadata["coverage"] == {"complete": 119, "insufficient_time_coverage": 1}
    assert len(metadata["undefined_metric_cells"]) == 1
    assert any(text.get_text() == "—" for ax in fig.axes for text in ax.texts)
    assert any(text.get_text() == "n/a" for ax in fig.axes for text in ax.texts)
    plt.close(fig)
    raw, _, raw_metadata = draw_numerical_controls(rows, comparison_metric="integrated_absolute_gap",
                                                   window_policy="common_observed")
    assert raw_metadata["undefined_metric_cells"] == []
    assert raw_metadata["coverage_rows"][2]["display_value"] == rows[2]["integrated_absolute_gap"]
    plt.close(raw)


def test_s3_energy_window_is_inferred_or_selected_explicitly_without_a_fallback():
    rows = numerical_rows(window_policy="common_observed")
    other_window = [{**row, "comparison_horizon_tau": 480., "coverage_status": "insufficient_time_coverage",
                     "observed_coverage_status": "insufficient_time_coverage",
                     "relative_mean_absolute_gap": np.nan, "integrated_absolute_gap": np.nan} for row in rows]
    with pytest.raises(ValueError, match="select comparison_horizon explicitly"):
        draw_numerical_controls(rows + other_window, window_policy="common_observed")
    fig, _, metadata = draw_numerical_controls(rows + other_window, comparison_horizon=159.8,
                                               window_policy="common_observed")
    assert metadata["comparison_horizon_tau"] == 159.8 and metadata["comparisons"] == 120
    assert metadata["coverage"]["complete"] == 120
    plt.close(fig)
    with pytest.raises(ValueError, match="no comparisons use"):
        draw_numerical_controls(rows, comparison_horizon=200., window_policy="common_observed")
    with pytest.raises(ValueError, match="finite and positive"):
        draw_numerical_controls(rows, comparison_horizon=np.inf, window_policy="common_observed")
    with pytest.raises(ValueError, match="unsupported energy comparison"):
        draw_numerical_controls(rows, comparison_metric="mean_relative_change")
    rows[0].pop("relative_mean_absolute_gap")  # the obsolete residual field is present and must not be used
    with pytest.raises(ValueError, match="missing full-energy comparison fields"):
        draw_numerical_controls(rows, window_policy="common_observed")


def test_s3_pairwise_endpoint_windows_preserve_held_intervals_and_metric_units():
    from theory.scaling import energy_curve_comparison

    rows = numerical_rows()
    for index, row in enumerate(rows):
        reference_end, observed_end = 150. + 10 * (index % 3), 100. + 12 * (index % 5)
        row.update(energy_curve_comparison([0., reference_end], [2., 2.],
                                           [0., observed_end], [2., 1.], window_policy="pair_max_last_value"))
        # The linear gap contributes observed_end/2 before last-value hold,
        # then a constant unit gap through the pair's later endpoint.
        assert row["integrated_absolute_gap"] == pytest.approx(reference_end - observed_end / 2)
    fig, caption, metadata = draw_numerical_controls(rows)
    assert metadata["window_policy"] == "pair_max_last_value" and metadata["comparison_horizon_tau"] is None
    assert metadata["comparison_horizons_tau"] == [150., 160., 170.]
    assert metadata["comparison_horizon_range_tau"] == [150., 170.]
    assert metadata["coverage"] == {"complete": 120, "insufficient_time_coverage": 0}
    assert metadata["observed_coverage"]["last_value_extended"] == 120
    assert metadata["coverage_rows"][1]["held_duration_tau"] == 48.
    assert metadata["coverage_rows"][1]["metric_value"] == pytest.approx(.325)
    assert metadata["coverage_rows"][1]["display_value"] == pytest.approx(32.5)
    assert "user-specified approximation, not an observed continuation" in caption
    assert not any(patch.get_gid() == "insufficient-time-coverage" for ax in fig.axes for patch in ax.patches)
    plt.close(fig)
    raw, _, raw_metadata = draw_numerical_controls(rows, comparison_metric="integrated_absolute_gap")
    assert raw_metadata["coverage_rows"][1]["metric_value"] == raw_metadata["coverage_rows"][1]["display_value"] == 104.
    assert raw_metadata["display_scale"] == 1.
    plt.close(raw)
    with pytest.raises(ValueError, match="do not accept a fixed"):
        draw_numerical_controls(rows, comparison_horizon=160.)
    rows[0]["comparison_horizon_tau"] = 160.
    with pytest.raises(ValueError, match="later recorded endpoint"):
        draw_numerical_controls(rows)


def test_s3_retains_smoke_quadrature_and_step_controls_from_its_declared_reference():
    rows = []
    for original in [row for row in numerical_rows() if row["bins"] == 321 and row["epsilon"] == .4]:
        for bins, quadrature, dt in ((21, 3, 1.), (31, 3, 1.), (21, 5, 1.), (21, 3, .5)):
            rows.append({**original, "bins": bins, "quadrature": quadrature, "dt": dt,
                         "opinion_method": "measure", "reference_bins": 21,
                         "reference_quadrature": 3, "reference_dt": 1.,
                         "request_specification": fingerprint({"dt": dt}),
                         "relative_mean_absolute_gap": quadrature / 1000})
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
            cases[identifier] = {**p, "r": p["ratio"], "tau": np.array([0., .1, 1., 480.]),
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
    assert metadata["metric"] == "relative_mean_absolute_gap" and metadata["metric_units"] == "percent"
    assert metadata["comparison_horizon_tau"] is None
    assert metadata["comparison_horizons_tau"] == [480.]
    assert metadata["window_policy"] == "pair_max_last_value"
    assert metadata["aggregation"] == "displayed_configuration"
    assert "B=241" in caption and "alpha=0.08" in caption
    assert "absolute raw-energy gap" in caption and "No individual plateau is subtracted" in caption
    assert fig.axes[1].get_ylabel() == "Mean energy gap (%)"
    assert max(fig.axes[1].lines[0].get_xdata()) == .08
    fig.canvas.draw()
    for top, bottom in zip(fig.axes[:4], fig.axes[4:], strict=True):
        assert top.get_xlim() == bottom.get_xlim()
        assert not top.get_xlabel() and not top.get_xticklabels()
        assert not any(tick.get_visible() for tick in top.get_xticklines(minor=False) + top.get_xticklines(minor=True))
        assert bottom.get_xlabel() and bottom.get_xticklabels()
    for indices in ((0, 4), (2, 6), (1, 3, 5, 7)):
        reference = fig.axes[indices[0]]
        for i in indices:
            assert fig.axes[i].get_ylim() == reference.get_ylim()
            assert fig.axes[i].get_yticklabels()
    assert fig.axes[0].get_ylim() != fig.axes[2].get_ylim()
    assert fig.axes[1].get_yscale() == "log"
    plt.close(fig)
    # Obsolete derived curve-gap tables must not affect a new area figure.
    # Both energy paths and errors use the explicitly selected scalar cohort.
    for original in list(comparisons):
        comparisons.append({**original, "recommender": "structure_random_l0", "relative_max": 99.})
    for comparison in comparisons:
        if comparison["dynamics"] == "deffuant":
            comparison["relative_max"] = 55.
    fig, _, metadata = draw_scaling(data, parameters={"dynamics": "hk", "recommender": "opinion_random", "steepness": 4})
    assert metadata["parameters"]["dynamics"] == "hk"
    assert max(fig.axes[1].lines[0].get_ydata()) < 3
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
                cases[identifier] = {**p, "r": p["ratio"], "tau": np.array([0., 1., 480.]),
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


def test_scaling_area_error_uses_branch_sensitive_integrals_from_recorded_scalars():
    tasks, cases = [], {}
    reference = np.array([1., .8, .4, 0., 0.])
    branched = np.array([1., .8, .4, .2, .2])
    for alpha, energy in ((.0025, reference), (.02, branched)):
        p = parameters(recommender="opinion_random", steepness=4, alpha=alpha)
        identifier = str(alpha)
        tasks.append(dict(id=identifier, kind="measure", roles=["scaling"], parameters=p, request_options={}))
        cases[identifier] = {**p, "r": p["ratio"], "tau": np.arange(5.),
                             "node_energy": energy, "edge_energy": 2 * energy}

    def obsolete_table(*args):
        raise AssertionError("area figures must use authenticated scalar inputs, not obsolete curve-gap tables")

    data = SimpleNamespace(plan={"tasks": tasks}, rows=obsolete_table,
        bundle=SimpleNamespace(manifest={"records": {name: {} for name in cases}},
                               case=lambda task, fields: cases[task["id"]]))
    fig, _, metadata = draw_scaling(data)
    # The raw absolute gap has area .3; normalize by T=4 and Uref(0)=1.
    # The calculation is a fraction .075, converted to7.5 only when plotted.
    expected = 7.5
    assert len(metadata["error_points"]) == 2
    assert all(point["metric_value"] == pytest.approx(.075)
               and point["display_value"] == pytest.approx(expected)
               for point in metadata["error_points"])
    assert fig.axes[1].lines[0].get_ydata()[0] == pytest.approx(expected)
    assert fig.axes[3].lines[0].get_ydata()[0] == pytest.approx(expected)
    plt.close(fig)
    fig, _, metadata = draw_scaling(data, comparison_metric="integrated_absolute_gap", comparison_horizon=4,
                                     window_policy="common_observed")
    assert metadata["display_scale"] == 1 and metadata["metric_units"] == "energy_times_scaled_time"
    assert fig.axes[1].lines[0].get_ydata()[0] == pytest.approx(.3)
    assert fig.axes[3].lines[0].get_ydata()[0] == pytest.approx(.6)
    plt.close(fig)
    fig, _, metadata = draw_scaling(data, comparison_horizon=480, window_policy="common_observed")
    assert metadata["coverage"] == {"complete": 0, "insufficient_time_coverage": 2}
    assert all(point["metric_value"] is None and point["display_value"] is None
               for point in metadata["error_points"])
    assert np.isnan(fig.axes[1].lines[0].get_ydata()).all()
    plt.close(fig)


def test_scaling_pair_window_holds_the_shorter_curve_and_records_the_extension():
    tasks, cases = [], {}
    for alpha, time, energy in ((.0025, [0., 1., 2.], [1., 0., 0.]),
                                (.02, [0., 1., 2., 4.], [1., .5, 0., 0.])):
        p = parameters(recommender="opinion_random", steepness=4, alpha=alpha)
        identifier = str(alpha)
        tasks.append(dict(id=identifier, kind="measure", roles=["scaling"], parameters=p, request_options={}))
        cases[identifier] = {**p, "r": p["ratio"], "tau": np.asarray(time),
                             "node_energy": np.asarray(energy), "edge_energy": 2 * np.asarray(energy)}
    data = SimpleNamespace(plan={"tasks": tasks}, bundle=SimpleNamespace(
        manifest={"records": {name: {} for name in cases}}, case=lambda task, fields: cases[task["id"]]))
    fig, caption, metadata = draw_scaling(data)
    assert metadata["comparison_horizon_range_tau"] == [4., 4.]
    assert all(point["metric_value"] == pytest.approx(.125)
               and point["display_value"] == pytest.approx(12.5)
               and point["reference_held_duration_tau"] == 2
               and point["held_duration_tau"] == 0
               and point["observed_coverage_status"] == "last_value_extended"
               for point in metadata["error_points"])
    assert "continued at its last recorded value" in caption
    assert any(line.get_linestyle() == ":" for line in fig.axes[0].lines)
    plt.close(fig)


def test_scaling_preserves_true_zero_area_changes_on_the_axis():
    tasks, cases = [], {}
    for alpha in (.0025, .02):
        p = parameters(recommender="opinion_random", steepness=4, alpha=alpha)
        identifier = str(alpha)
        tasks.append(dict(id=identifier, kind="measure", roles=["scaling"], parameters=p, request_options={}))
        cases[identifier] = {**p, "r": p["ratio"], "tau": np.arange(5.),
                             "node_energy": np.array([1., .8, .4, 0., 0.]),
                             "edge_energy": np.array([2., 1.6, .8, 0., 0.])}
    data = SimpleNamespace(plan={"tasks": tasks},
        bundle=SimpleNamespace(manifest={"records": {name: {} for name in cases}},
                               case=lambda task, fields: cases[task["id"]]))
    fig, _, metadata = draw_scaling(data)
    assert all(point["metric_value"] == 0 and point["display_value"] == 0 for point in metadata["error_points"])
    assert fig.axes[1].get_yscale() == "symlog" and fig.axes[1].get_ylim()[0] == 0
    fig.canvas.draw()
    plt.close(fig)

    # A zero on the node side must also set the scale of the nonzero edge gaps.
    cases["0.02"]["edge_energy"][2] += .1
    fig, _, _ = draw_scaling(data)
    assert fig.axes[3].get_yscale() == "symlog"
    assert fig.axes[1].get_ylim() == fig.axes[3].get_ylim()
    assert 0 < fig.axes[3].lines[0].get_ydata()[0] < fig.axes[3].get_ylim()[1]
    plt.close(fig)
