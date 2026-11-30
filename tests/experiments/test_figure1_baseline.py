"""Figure 1 maps saved physical states to every displayed panel consistently."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pytest

from ehk.domain import parse_metadata
from ehk.metrics.evaluation import MeasurementEvaluator
from ehk.metrics.state import MeasurementRecord
from ehk.metrics.trajectory import pathway_index
from ehk.micro.observables import calc_active_step
from experiments.paper.mechanisms.pathway_formation import plot_baseline as plot


class SavedStateFixture:
    """Replace only the raw-reader boundary; use actual metrics and layouts."""

    def __init__(self, *, name="fixture-pbs", rewiring_step=10, reverse_order=False):
        self.metadata = parse_metadata(
            {
                "UniqueName": name,
                "NodeCount": 12,
                "NodeFollowCount": 2,
                "HKParams": {"Tolerance": 0.45, "Influence": 0.05, "RewiringRate": 0.025},
            }
        )
        self.directory = name
        self.max_step = 40
        self.rewiring_step = rewiring_step
        self.reverse_order = reverse_order
        initial = np.linspace(-0.95, 0.95, 12)
        clustered = np.repeat([-0.5, 0.5], 6)
        self.opinions = np.array(
            [(1 - min(step / 20, 1)) * initial + min(step / 20, 1) * clustered for step in range(self.max_step + 1)]
        )

    def get_graph(self, step):
        edges = []
        for source in range(12):
            targets = (
                [(source + 1) % 12, (source + 6) % 12]
                if step < self.rewiring_step
                else [source // 6 * 6 + (source + offset) % 6 for offset in (1, 2)]
            )
            edges.extend((source, target) for target in targets)
        graph = nx.DiGraph()
        graph.add_nodes_from(reversed(range(12)) if self.reverse_order else range(12))
        graph.add_edges_from(reversed(edges) if self.reverse_order else edges)
        return graph


@pytest.fixture(scope="module")
def measured_cases():
    return (plot.load_case(SavedStateFixture()), plot.load_case(SavedStateFixture(name="fixture-sbp", rewiring_step=3)))


def test_load_case_uses_actual_snapshot_states_and_canonical_pathway_integral(measured_cases):
    record = SavedStateFixture()
    measurement = MeasurementRecord.from_saved_record(record)
    evaluator = MeasurementEvaluator()
    steps, homophily, polarization, subjective = evaluator.indices(measurement)
    active_step = int(calc_active_step(steps, subjective, 0.98, 0.75)[1])
    case = measured_cases[0]

    assert case.active_step == active_step > 0
    assert case.terminal_step == record.max_step
    assert case.pathway_index == pytest.approx(pathway_index(polarization, homophily))
    assert set(steps).issubset(case.steps)
    assert case.steps[0] == 0 and case.steps[-1] == record.max_step
    assert [snapshot.normalized_time for snapshot in case.snapshots] == [0.1, 0.25, 0.5, 1.0]
    assert [snapshot.step for snapshot in case.snapshots] == [int(time * active_step) for time in (0.1, 0.25, 0.5, 1.0)]

    for snapshot in case.snapshots:
        np.testing.assert_array_equal(snapshot.opinions, record.opinions[snapshot.step])
        np.testing.assert_array_equal(snapshot.edges, sorted(record.get_graph(snapshot.step).edges()))
        expected_p, expected_s, expected_h = evaluator.point(measurement, snapshot.step)
        np.testing.assert_allclose([snapshot.I_p, snapshot.I_s, snapshot.I_h], [expected_p, expected_s, expected_h])
        (index,) = np.flatnonzero(case.steps == snapshot.step)
        np.testing.assert_allclose(
            [case.I_p[index], case.I_h[index], case.I_s[index]], [snapshot.I_p, snapshot.I_h, snapshot.I_s]
        )


def test_layout_is_repeatable_and_independent_of_graph_insertion_order(measured_cases):
    repeated = plot.load_case(SavedStateFixture())
    reordered = plot.load_case(SavedStateFixture(reverse_order=True))
    for expected, again, shuffled in zip(measured_cases[0].snapshots, repeated.snapshots, reordered.snapshots):
        assert expected.positions.shape == (12, 2)
        assert np.isfinite(expected.positions).all()
        np.testing.assert_array_equal(expected.positions, again.positions)
        np.testing.assert_array_equal(expected.positions, shuffled.positions)


def _marker_points(axis, marker):
    return np.array(
        [
            [float(line.get_xdata()[0]), float(line.get_ydata()[0])]
            for line in axis.lines
            if line.get_marker() == marker and len(line.get_xdata()) == 1
        ]
    )


def test_render_maps_all_four_snapshots_to_every_index_and_both_phase_paths(measured_cases):
    figure = plot.render_figure(measured_cases)
    try:
        axes = {axis.get_label(): axis for axis in figure.axes}
        for case, panel in zip(measured_cases, ("b", "d")):
            for metric, marker in (("I_p", "o"), ("I_h", "s"), ("I_s", "^")):
                expected = [
                    [snapshot.step / case.active_step, getattr(snapshot, metric)] for snapshot in case.snapshots
                ]
                np.testing.assert_allclose(_marker_points(axes[panel], marker), expected)
            assert {"1", "2", "3", "4"}.issubset(text.get_text() for text in axes[panel].texts)

        phase = axes["e"]
        for case, marker in zip(measured_cases, ("o", "D")):
            np.testing.assert_allclose(
                _marker_points(phase, marker), [[snapshot.I_p, snapshot.I_h] for snapshot in case.snapshots]
            )
        assert {f"{prefix}{index}" for prefix in ("a", "c") for index in range(1, 5)}.issubset(
            text.get_text() for text in phase.texts
        )
        figure.canvas.draw()
    finally:
        plt.close(figure)


def test_top_index_panel_keeps_only_its_horizontal_axis_line(measured_cases):
    figure = plot.render_figure(measured_cases)
    try:
        axes = {axis.get_label(): axis for axis in figure.axes}
        top, bottom = axes["b"], axes["d"]
        figure.canvas.draw()
        assert top.spines["bottom"].get_visible()
        assert top.get_xlabel() == ""
        assert all(not tick.tick1line.get_visible() for tick in top.xaxis.get_major_ticks())
        assert all(not tick.label1.get_visible() for tick in top.xaxis.get_major_ticks())
        assert top.get_shared_x_axes().joined(top, bottom)
        assert bottom.get_xlabel()
    finally:
        plt.close(figure)


@pytest.mark.parametrize("removed_option", [["--version", "1"], ["--landscape", "observational"]])
def test_cli_rejects_removed_figure_and_landscape_branches(removed_option, capsys):
    with pytest.raises(SystemExit) as error:
        plot.main(removed_option)
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
