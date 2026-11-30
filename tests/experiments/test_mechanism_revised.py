"""The revised layout preserves the requested cohort and aggregation units."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.paper.analysis.records import ScenarioStatistics
from experiments.paper.mechanism_cases import plot_cluster_and_repost_revised as plot


def observation(**changes):
    record = ScenarioStatistics(
        name="s_grad_example", origin="source", recsys_type="OpinionM9",
        post_retain_count=0, repost_rate=0., pathway_integral=.2,
        last_opinion_peak_count=1,
        opinion_diff_seg_mean=np.array([1., 2., 3., 4., 5.]),
        opinion_diff_seg_std=np.full(5, 100.),
    )
    return replace(record, **changes)


def test_selection_pools_all_original_opinion_histories_and_structure_zero():
    expected = [observation(recsys_type=policy, post_retain_count=history)
                for policy, history in (("StructureM9", 0), ("OpinionM9", 0),
                                        ("OpinionM9", 2), ("OpinionM9", 6))]
    excluded = [
        observation(recsys_type="StructureM9", post_retain_count=2),
        observation(post_retain_count=4),
        observation(recsys_type="RandomM9"),
        observation(name="another_experiment"),
        observation(pathway_integral=None),
        observation(pathway_integral=float("nan")),
    ]
    selected = plot.select_cohort(expected + excluded)
    assert len(selected) == 4
    assert all(actual is wanted for actual, wanted in zip(selected, expected))


def test_terminal_groups_use_cutoff_boundary_and_zero_repost_distinction():
    rows = [observation(pathway_integral=integral, repost_rate=repost)
            for integral in (.599999, .6) for repost in (0., .000001)]
    table = plot.terminal_counts(rows, .6)
    observed = {(item["pathway"], item["repost"]): item["n_observed"]
                for item in table if item["policy"] == "OpinionM9"}
    assert observed == {("PbS", False): 1, ("PbS", True): 1,
                        ("SbP", False): 1, ("SbP", True): 1}
    # Both exact .6 observations change groups when the supplied cutoff changes.
    table = plot.terminal_counts(rows, .7)
    assert sum(item["n_observed"] for item in table if item["pathway"] == "SbP") == 0


def test_terminal_stacks_count_runs_and_retain_missing_outcome_coverage():
    rows = [observation(last_opinion_peak_count=peak) for peak in (1, 2, 3, 7, None)]
    table = plot.terminal_counts(rows, .6)
    cell = next(item for item in table if item["pathway"] == "PbS"
                and not item["repost"] and item["policy"] == "OpinionM9")
    assert cell["n_selected"] == 5
    assert cell["n_observed"] == 4
    assert [cell[f"peaks_{k}"] for k in (1, 2, 3)] == [1, 1, 2]
    assert sum(cell[f"peaks_{k}"] for k in (1, 2, 3)) == cell["n_observed"]
    np.testing.assert_allclose([cell[f"share_peaks_{k}"] for k in (1, 2, 3)], [.25, .25, .5])


def test_terminal_shares_sum_to_one_independent_of_policy_sample_size():
    structure = [observation(recsys_type="StructureM9", last_opinion_peak_count=peak)
                 for peak in (1, 2, 3, 7)]
    opinion = [observation(last_opinion_peak_count=peak) for peak in (1, 2, 3, 7)] * 3
    table = plot.terminal_counts(structure + opinion, .6)
    cells = {item["policy"]: item for item in table if item["n_observed"]}
    assert cells["StructureM9"]["n_observed"] == 4
    assert cells["OpinionM9"]["n_observed"] == 12
    for cell in cells.values():
        shares = [cell[f"share_peaks_{k}"] for k in (1, 2, 3)]
        np.testing.assert_allclose(shares, [.25, .25, .5])
        np.testing.assert_allclose(sum(shares), 1.)
    assert all(item[f"share_peaks_{k}"] is None
               for item in table if not item["n_observed"] for k in (1, 2, 3))


def test_compact_layout_keeps_percent_semantics_and_annotations_inside_panel_a():
    import matplotlib.pyplot as plt

    summaries = [dict(policy="pooled", p=p, channel=channel, metric=metric,
                      median=3., q1=1., q3=5., status="estimated")
                 for p in plot.bridge_lines.P_VALUES for channel in plot.bridge_lines.CHANNELS
                 for metric in plot.bridge_lines.METRICS]
    figure, _ = plot.render_revised(bridge_data=dict(summaries=summaries, tau=16))
    try:
        figure.canvas.draw()
        axis = figure.axes[0]
        assert figure._supxlabel is None
        assert axis.get_xlabel() == ""
        assert figure.get_figheight() < 7.5
        assert axis.get_ylim()[1] > 1
        np.testing.assert_allclose(axis.get_yticks(), [0, .25, .5, .75, 1])
        formatter = axis.yaxis.get_major_formatter()
        assert formatter(0) == "0%" and formatter(1) == "100%"
        note = next(item for item in axis.texts if item.get_text().startswith("Left: structure"))
        renderer = figure.canvas.get_renderer()
        bounds = axis.get_window_extent(renderer)
        for artist in (axis.get_legend(), note):
            box = artist.get_window_extent(renderer)
            assert bounds.x0 <= box.x0 < box.x1 <= bounds.x1
            assert bounds.y0 <= box.y0 < box.y1 <= bounds.y1
    finally:
        plt.close(figure)


def test_late_window_sums_displacements_and_pools_policies_within_pathway():
    rows = [
        observation(pathway_integral=.2, recsys_type="StructureM9"),
        observation(pathway_integral=.3, post_retain_count=6,
                    opinion_diff_seg_mean=np.array([3., 6., 6., 8., 10.])),
    ]
    table = plot.merged_windows(plot.window_cohort(rows))
    available = [item for item in table if item["pathway"] == "PbS" and not item["repost"]]
    assert [item["n"] for item in available] == [2, 2, 2]
    np.testing.assert_allclose([item["mean"] for item in available], [2., 4., 18.])
    # The last coordinate is (12 + 24) / 2, without dividing the late sum by 3.
    assert available[-1]["interval"] == "0.4-1.0"


def test_activity_separates_four_groups_with_exact_cutoff_in_sbp():
    rows = [observation(pathway_integral=integral, repost_rate=repost,
                        opinion_diff_seg_mean=np.array([1., 2., 3., 4., 5.]) * scale)
            for integral, repost, scale in ((.599999, 0., 1.), (.599999, .1, 2.),
                                            (.6, 0., 3.), (.6, .1, 4.))]
    table = plot.merged_windows(rows, cutoff=.6)
    assert len(table) == 12
    for pathway, repost, scale in (("PbS", False, 1.), ("PbS", True, 2.),
                                   ("SbP", False, 3.), ("SbP", True, 4.)):
        group = [item for item in table if (item["pathway"], item["repost"]) == (pathway, repost)]
        assert [item["n"] for item in group] == [1, 1, 1]
        np.testing.assert_allclose([item["mean"] for item in group], np.array([1., 2., 12.]) * scale)
    changed_cutoff = plot.merged_windows(rows, cutoff=.7)
    assert all(item["n"] == 0 and item["mean"] is None
               for item in changed_cutoff if item["pathway"] == "SbP")
    assert all(item["n"] == 2 for item in changed_cutoff if item["pathway"] == "PbS")


def test_activity_spread_is_between_runs_and_ignores_unidentified_covariance():
    rows = [observation(), observation(opinion_diff_seg_mean=np.array([3., 6., 6., 8., 10.]))]
    baseline = plot.merged_windows(rows)
    changed = plot.merged_windows([
        replace(row, opinion_diff_seg_std=np.array([1., 200., 3., 400., 5.]))
        for row in rows
    ])
    assert baseline == changed
    available = [item for item in baseline if item["pathway"] == "PbS" and not item["repost"]]
    np.testing.assert_allclose([item["between_run_sd"] for item in available], [1., 2., 6.])


def test_absent_repost_group_has_no_fabricated_zero_observation():
    table = plot.merged_windows([observation()])
    missing = [item for item in table if item["pathway"] != "PbS" or item["repost"]]
    assert len(table) == 12 and len(missing) == 9
    assert all(item["n"] == 0 and item["mean"] is None
               and item["between_run_sd"] is None for item in missing)


def test_missing_window_measurements_are_excluded_without_filling_zero():
    available = observation()
    missing = observation(opinion_diff_seg_mean=None, opinion_diff_seg_std=None)
    rows = plot.window_cohort([available, missing])
    assert len(rows) == 1 and rows[0] is available
    late = next(item for item in plot.merged_windows(rows)
                if item["pathway"] == "PbS" and not item["repost"] and item["interval"] == "0.4-1.0")
    assert late["n"] == 1 and late["mean"] == 12.


def test_complete_cli_requires_bridge_source_before_reading_statistics(monkeypatch):
    def unexpected_read(*args, **kwargs):
        raise AssertionError("invalid CLI must not read source databases")

    monkeypatch.setattr(plot, "resolve_statistics_databases", unexpected_read)
    with pytest.raises(SystemExit) as error:
        plot.main([])
    assert error.value.code == 2


def test_preview_rejects_bridge_source_without_reading_it(monkeypatch):
    def unexpected_read(*args, **kwargs):
        raise AssertionError("preview must not read bridge data")

    monkeypatch.setattr(plot.bridge_lines, "load_line_data", unexpected_read)
    with pytest.raises(SystemExit) as error:
        plot.main(["--preview", "--bridge-analysis", "not-opened"])
    assert error.value.code == 2


def test_complete_cli_rejects_output_containing_statistics_input(tmp_path, monkeypatch):
    database = tmp_path / "stats.sqlite"
    database.write_bytes(b"protected")
    monkeypatch.setattr(plot, "resolve_statistics_databases", lambda selected: (database,))
    with pytest.raises(ValueError, match="Output overlaps protected input"):
        plot.main(["--bridge-analysis", "not-opened", "--output", str(tmp_path)])
    assert database.read_bytes() == b"protected"


def test_preview_exports_without_reading_either_source(tmp_path, monkeypatch):
    def unexpected_read(*args, **kwargs):
        raise AssertionError("preview must not read scientific inputs")

    monkeypatch.setattr(plot, "read_statistics", unexpected_read)
    monkeypatch.setattr(plot, "resolve_statistics_databases", unexpected_read)
    monkeypatch.setattr(plot.bridge_lines, "load_line_data", unexpected_read)
    receipt = plot.main(["--preview", "--output", str(tmp_path / "preview")])
    assert receipt["preview"] is True and receipt["selected_runs"] is None
    assert "bridge" not in receipt
    assert len(receipt["figure_files"]) == 3
    assert receipt["source_tables"] == {}
    assert all((tmp_path / "preview" / name).is_file() for name in receipt["figure_files"])
