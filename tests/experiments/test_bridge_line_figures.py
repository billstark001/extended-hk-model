"""Fixed-design policy pooling and line display from portable bridge tables."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import PathCollection
import matplotlib.pyplot as plt
import numpy as np

from experiments.paper.reposting.natural_evolution import line_figures as lines


def point(identifier, value, *, policy="OpinionM9", cell="A", metric="mean_count", channel="U", p=0.):
    return dict(id=identifier, policy=policy, parameter_cell=cell, p=p, channel=channel,
                metric=metric, value=value, status="estimated" if value is not None else "no_exposure")


class PolicyMixtureTests(unittest.TestCase):
    def test_equal_cell_policy_mixture_uses_runs_not_averaged_policy_quantiles(self):
        rows = [point("oa0", 0), point("oa1", 2), point("ob", 100, cell="B"),
                point("sa", 10, policy="StructureM9"), point("sb", 20, policy="StructureM9", cell="B")]
        summaries = lines.summarize_pooled(rows, cells=("A", "B"), p_values=(0.,))
        mixed = next(row for row in summaries if row["channel"] == "U" and row["metric"] == "mean_count")
        self.assertEqual(mixed["mean"], 32.75)
        self.assertEqual((mixed["q1"], mixed["median"], mixed["q3"]), (2., 10., 20.))
        self.assertEqual((mixed["selected_n"], mixed["valid_n"], mixed["strata_supported"]), (5, 5, 4))

    def test_missing_stratum_is_not_removed_or_replaced_by_zero(self):
        rows = [point("o", 0), point("s", None, policy="StructureM9")]
        mixed = lines.summarize_pooled(rows, cells=("A",), p_values=(0.,))[0]
        self.assertEqual(mixed["status"], "missing_cell_support")
        self.assertIsNone(mixed["median"])
        self.assertEqual(json.loads(mixed["missing_strata"]), ["StructureM9:A"])
        self.assertEqual((mixed["valid_n"], mixed["na_n"]), (1, 1))
        self.assertEqual(json.loads(mixed["na_reasons"]), {"no_exposure": 1})

    def test_supported_partial_missingness_keeps_counts_and_zero(self):
        rows = [point("o", 0), point("s", 0, policy="StructureM9"),
                point("missing", float("inf"), policy="StructureM9")]
        mixed = lines.summarize_pooled(rows, cells=("A",), p_values=(0.,))[0]
        self.assertEqual((mixed["status"], mixed["median"], mixed["q1"], mixed["q3"]), ("estimated", 0., 0., 0.))
        self.assertEqual((mixed["selected_n"], mixed["valid_n"], mixed["na_n"]), (3, 2, 1))

    def test_duplicate_and_identity_drift_are_rejected(self):
        for rows in ([point("same", 1), point("same", 1)],
                     [point("same", 1), point("same", 1, policy="StructureM9", channel="O")]):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "duplicate|identity changes"):
                lines.summarize_pooled(rows, cells=("A",), p_values=(0.,))

    def test_unknown_stratum_and_empty_plan_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unplanned"):
            lines.summarize_pooled([point("extra", 1, cell="unexpected")], cells=("A",), p_values=(0.,))
        with self.assertRaisesRegex(ValueError, "nonempty"):
            lines.summarize_pooled([], cells=(), p_values=(0.,))


class BridgeLineRenderingTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def summaries(self):
        return [dict(policy=policy, p=p, channel=channel, metric=metric, median=3.+p,
                     q1=1.+p, q3=5.+p, status="estimated")
                for policy in ("pooled", *lines.POLICIES) for p in lines.P_VALUES
                for channel in lines.CHANNELS for metric in lines.METRICS]

    def test_error_bars_are_marker_free_and_turnover_has_both_line_styles(self):
        fig, axes = plt.subplots(1, 3)
        lines.draw_line_panels(axes, self.summaries())
        for ax in axes:
            self.assertFalse(any(isinstance(artist, PathCollection) for artist in ax.collections))
            for container in ax.containers:
                center = container.lines[0]
                self.assertEqual(center.get_marker(), 'None')
                self.assertEqual(center.get_xdata().tolist(), list(lines.P_VALUES))
        self.assertEqual([container.lines[0].get_linestyle() for container in axes[1].containers], ["-"]*3+["--"]*3)
        self.assertEqual([ax.get_yscale() for ax in axes], ["log", "symlog", "linear"])

    def test_positive_stock_limits_cover_all_quartiles_without_a_zero_baseline(self):
        summaries = self.summaries()
        for row in summaries:
            if row["metric"] == "mean_count":
                row.update(q1=40., median=85., q3=150.)
        fig, axes = plt.subplots(1, 3)
        lines.draw_line_panels(axes, summaries)
        low, high = axes[0].get_ylim()
        self.assertGreater(low, 0)
        self.assertLess(low, 40.)
        self.assertGreater(high, 150.)
        ticks = axes[0].get_yticks()
        self.assertTrue(set((40., 60., 80., 100., 150.)).issubset(set(ticks)))

    def test_stock_zero_single_level_and_unavailable_have_finite_unclipped_limits(self):
        for scenario in ("zero_and_positive", "all_zero", "single_positive", "all_na"):
            with self.subTest(scenario=scenario):
                summaries = self.summaries()
                for row in summaries:
                    if row["metric"] == "mean_count":
                        if scenario == "zero_and_positive":
                            row.update(q1=0., median=40., q3=80.)
                        elif scenario == "all_zero":
                            row.update(q1=0., median=0., q3=0.)
                        elif scenario == "single_positive":
                            row.update(q1=100., median=100., q3=100.)
                        else:
                            row.update(status="missing_cell_support", q1=None, median=None, q3=None)
                fig, axes = plt.subplots(1, 3)
                lines.draw_line_panels(axes, summaries)
                low, high = axes[0].get_ylim()
                self.assertTrue(np.isfinite([low, high]).all())
                self.assertLess(low, high)
                if scenario == "single_positive":
                    self.assertEqual(axes[0].get_yscale(), "log")
                    self.assertTrue(low < 100. < high)
                    self.assertGreaterEqual(len(axes[0].get_yticks()), 3)
                else:
                    self.assertEqual(axes[0].get_yscale(), "symlog")
                    self.assertEqual(low, 0.)
                    if scenario == "zero_and_positive":
                        self.assertGreater(high, 80.)
                plt.close(fig)

    def test_policy_supplement_uses_one_stock_scale_and_range_for_both_policies(self):
        summaries = self.summaries()
        for row in summaries:
            if row["metric"] == "mean_count":
                if row["policy"] == "OpinionM9":
                    row.update(q1=60., median=100., q3=160.)
                elif row["policy"] == "StructureM9":
                    row.update(q1=40., median=80., q3=120.)
        data = dict(summaries=summaries, tau=16, horizon=128,
                    receipt=dict(measured_runs=575, selected_runs=576, unavailable_runs=1))
        fig = lines.render_policy_supplement(data)
        upper, lower = fig.axes[0], fig.axes[3]
        self.assertEqual(upper.get_yscale(), "log")
        self.assertEqual(upper.get_ylim(), lower.get_ylim())
        self.assertEqual(upper.get_yticks().tolist(), lower.get_yticks().tolist())
        self.assertTrue(0 < upper.get_ylim()[0] < 40. < 160. < upper.get_ylim()[1])

    def test_unavailable_summary_breaks_the_line_instead_of_becoming_zero(self):
        summaries = self.summaries()
        selected = next(row for row in summaries if row["policy"] == "pooled" and row["p"] == .1
                        and row["channel"] == "U" and row["metric"] == "mean_count")
        selected.update(status="missing_cell_support", median=None, q1=None, q3=None)
        fig, axes = plt.subplots(1, 3)
        lines.draw_line_panels(axes, summaries)
        self.assertTrue(np.isnan(axes[0].containers[0].lines[0].get_ydata()[1]))

    def test_supplement_orders_opinion_above_structure_and_caption_explains_spread(self):
        data = dict(summaries=self.summaries(), tau=16, horizon=128,
                    receipt=dict(measured_runs=575, selected_runs=576, unavailable_runs=1))
        fig = lines.render_policy_supplement(data)
        self.assertIn("Opinion", fig.axes[0].get_title(loc="left"))
        self.assertIn("Structure", fig.axes[3].get_title(loc="left"))
        self.assertIn("not confidence intervals", lines.line_caption(data))
        self.assertIn("575/576", lines.line_caption(data))

    def test_output_cannot_overlap_analysis_before_opening_tables(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)/"analysis"
            with mock.patch.object(lines, "AnalysisTables") as tables, self.assertRaisesRegex(ValueError, "overlaps"):
                lines.load_line_data(source, source/"figures")
            tables.assert_not_called()

    def test_published_protected_inputs_are_still_respected(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)/"analysis"
            raw = Path(temporary)/"native"
            with mock.patch.object(lines, "AnalysisTables") as tables:
                reader = tables.return_value.__enter__.return_value
                reader.binding = {"protected_inputs": [{"path": str(raw)}]}
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    lines.load_line_data(source, raw/"figures")
                reader.rows.assert_not_called()


if __name__ == "__main__":
    unittest.main()
