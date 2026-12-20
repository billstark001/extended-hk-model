"""Figure 1 maps saved physical states to every displayed panel consistently."""

import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pytest
from matplotlib.colors import to_rgba

from ehk.analysis.statistics import source_identity
from ehk.domain import parse_metadata
from ehk.metrics.evaluation import MeasurementEvaluator
from ehk.metrics.state import MeasurementRecord
from ehk.metrics.trajectory import pathway_index
from ehk.micro.activity import ActivityData
from ehk.micro.observables import calc_active_step
from experiments.paper.mechanisms.pathway_formation.baseline_data import load_case
from experiments.paper.mechanisms.pathway_formation.baseline_display import mass_aligned_positions, positive_activity
from experiments.paper.mechanisms.pathway_formation.plot_baseline import _staged_events, main
from experiments.paper.mechanisms.pathway_formation.render_baseline import render_with_protocol


def test_staged_event_reader_keeps_sqlite_sidecars_off_the_archive(tmp_path):
    from smp_bindings.events_db import load_events_db

    raw = tmp_path / "raw"
    raw.mkdir()
    database = raw / "events.db"
    with closing(sqlite3.connect(database)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE events (step INTEGER)")
        writer.execute("INSERT INTO events VALUES (42)")
        writer.commit()
    source = source_identity(raw)
    record = SimpleNamespace(events_db_path=str(database))
    scratch = tmp_path / "output"
    with _staged_events(record, source, scratch):
        assert Path(record.events_db_path).is_relative_to(scratch)
        with closing(load_events_db(record.events_db_path)) as reader:
            assert reader.execute("SELECT step FROM events").fetchone() == (42,)
            assert list(raw.iterdir()) == [database]
    assert record.events_db_path == str(database)
    assert not list(scratch.iterdir())
    assert source_identity(raw) == source


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
def test_staged_events_require_a_standalone_snapshot(tmp_path, suffix):
    database = tmp_path / "events.db"
    database.write_bytes(b"snapshot")
    (tmp_path / f"events.db{suffix}").write_bytes(b"pending")
    record = SimpleNamespace(events_db_path=str(database))
    with pytest.raises(ValueError, match="standalone"):
        with _staged_events(record, source_identity(tmp_path), tmp_path / "output"):
            pytest.fail("journal contents must not be discarded")


def test_staged_events_reject_changed_source_and_restore_path(tmp_path):
    database = tmp_path / "events.db"
    database.write_bytes(b"snapshot")
    source = source_identity(tmp_path)
    record = SimpleNamespace(events_db_path=str(database))
    database.write_bytes(b"modified")
    with pytest.raises(RuntimeError, match="changed"):
        with _staged_events(record, source, tmp_path / "output"):
            pytest.fail("unexpected database was accepted")
    assert record.events_db_path == str(database)
    assert not list((tmp_path / "output").iterdir())


def test_staged_events_require_output_outside_archive(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        main(["--workspace", str(tmp_path), "--output", str(tmp_path / "figures"), "--stage-events"])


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
    return (load_case(SavedStateFixture()), load_case(SavedStateFixture(name="fixture-sbp", rewiring_step=3)))


@pytest.fixture(scope="module")
def measured_activities(measured_cases):
    activities = []
    for index, case in enumerate(measured_cases):
        first_zero = 8 + 3 * index
        rewiring = np.full(case.terminal_step, 0.03)
        rewiring[first_zero:] = 0
        rewiring[first_zero + 2 :: 4] = 0.002
        displacement = np.full(case.terminal_step, 0.001 * (index + 1))
        activities.append(ActivityData(R=rewiring, V=displacement))
    return tuple(activities)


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
    repeated = load_case(SavedStateFixture())
    reordered = load_case(SavedStateFixture(reverse_order=True))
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


def test_render_maps_all_four_snapshots_to_every_index_and_both_phase_paths(measured_cases, measured_activities):
    figure, _ = render_with_protocol(measured_cases, measured_activities)
    try:
        axes = {axis.get_label(): axis for axis in figure.axes}
        assert {f"{prefix}{index}" for prefix in ("a", "b") for index in range(1, 5)}.issubset(axes)
        for case, panel in zip(measured_cases, ("e", "f")):
            for metric, marker in (("I_p", "o"), ("I_h", "s"), ("I_s", "^")):
                expected = [
                    [snapshot.step / case.active_step, getattr(snapshot, metric)] for snapshot in case.snapshots
                ]
                np.testing.assert_allclose(_marker_points(axes[panel], marker), expected)
            assert {"1", "2", "3", "4"}.issubset(text.get_text() for text in axes[panel].texts)
            assert axes[panel].get_ylabel() == ""

        phase = axes["g"]
        for case, marker in zip(measured_cases, ("o", "D")):
            np.testing.assert_allclose(
                _marker_points(phase, marker), [[snapshot.I_p, snapshot.I_h] for snapshot in case.snapshots]
            )
        assert {f"{prefix}{index}" for prefix in ("a", "b") for index in range(1, 5)}.issubset(
            text.get_text() for text in phase.texts
        )
        assert {text.get_text() for text in phase.get_legend().get_texts()} == {"PbS", "SbP"}
        figure.canvas.draw()
    finally:
        plt.close(figure)


def test_shared_axes_and_labels_keep_panel_meanings_readable(measured_cases, measured_activities):
    style_keys = ("font.size", "axes.linewidth", "savefig.bbox", "pdf.fonttype")
    before = {key: plt.rcParams[key] for key in style_keys}
    figure, _ = render_with_protocol(measured_cases, measured_activities)
    assert {key: plt.rcParams[key] for key in style_keys} == before
    try:
        axes = {axis.get_label(): axis for axis in figure.axes}
        top, bottom = axes["e"], axes["f"]
        figure.canvas.draw()
        assert top.spines["bottom"].get_visible()
        assert top.get_xlabel() == ""
        assert all(not tick.tick1line.get_visible() for tick in top.xaxis.get_major_ticks())
        assert all(not tick.label1.get_visible() for tick in top.xaxis.get_major_ticks())
        assert top.get_shared_x_axes().joined(top, bottom)
        assert bottom.get_xlabel()
        assert axes["c"].get_shared_x_axes().joined(axes["c"], axes["d"])
        for panel in ("c", "d"):
            assert axes[panel].get_xscale() == "symlog"
            assert axes[panel].xaxis.get_transform().linscale == pytest.approx(0.2)
            assert axes[panel].get_ylim()[0] == pytest.approx(1e-6)
        for panel, case in zip(("c", "d"), measured_cases):
            guides = [
                float(line.get_xdata()[0])
                for line in axes[panel].lines
                if len(line.get_xdata()) == 2
                and line.get_xdata()[0] == line.get_xdata()[1]
                and np.array_equal(line.get_ydata(), [0, 1])
            ]
            np.testing.assert_allclose(guides, [snapshot.step for snapshot in case.snapshots])
        assert axes["c"].get_legend() is None
        activity_legend = axes["d"].get_legend()
        assert activity_legend is not None
        assert {text.get_text().strip("$") for text in activity_legend.get_texts()} == {"R", "V"}

        shared_time_labels, column_times = [], {}
        for text in figure.texts:
            label = text.get_text().replace("$", "").replace("{", "").replace("}", "")
            if label == "t_n":
                shared_time_labels.append(text)
            else:
                try:
                    column_times[float(label)] = text
                except ValueError:
                    pass
        assert len(shared_time_labels) == 1
        assert sorted(column_times) == [0.1, 0.25, 0.5, 1.0]
        time_row = shared_time_labels[0].get_position()[1]
        for number, time in enumerate((0.1, 0.25, 0.5, 1.0), 1):
            label = column_times[time]
            assert label.get_position()[1] == pytest.approx(time_row)
            assert time_row < axes["opinion-colorbar"].get_position().y0
            for prefix in ("a", "b"):
                box = axes[f"{prefix}{number}"].get_position()
                assert label.get_position()[0] == pytest.approx(box.x0 + box.width / 2)
    finally:
        plt.close(figure)


def test_positive_activity_drops_zeros_without_diluting_or_losing_late_activity():
    values = np.array([2.0, 0.0, 2.0, 0.0, 2.0])
    before = values.copy()
    series = positive_activity(values, half_window=1)

    assert series.first_zero == 1
    np.testing.assert_array_equal(series.solid_t, [0])
    np.testing.assert_array_equal(series.solid_y, [2])
    assert series.smooth_t[-1] == 4
    np.testing.assert_allclose(series.smooth_y, 2)
    assert np.all(series.support > 0)
    np.testing.assert_array_equal(values, before)


def test_mass_alignment_preserves_geometry_up_to_one_isotropic_scale():
    positions = np.array([[-3.0, -1.0], [-2.0, 1.0], [2.0, -1.0], [3.0, 1.0]])
    opinions = np.array([-0.8, -0.8, 0.8, 0.8])
    before = positions.copy()
    aligned, diagnostics = mass_aligned_positions(positions, opinions)
    scale = diagnostics["isotropic_scale"]

    original_distances = np.linalg.norm(positions[:, None] - positions[None, :], axis=2)
    aligned_distances = np.linalg.norm(aligned[:, None] - aligned[None, :], axis=2)
    assert scale > 0
    np.testing.assert_allclose(aligned_distances / scale, original_distances, atol=1e-12)
    group_direction = aligned[opinions > 0].mean(axis=0) - aligned[opinions < 0].mean(axis=0)
    assert group_direction[0] == pytest.approx(0, abs=1e-12)
    assert group_direction[1] > 0
    np.testing.assert_array_equal(positions, before)


def test_activity_after_first_zero_remains_visible_as_a_paler_solid_line(measured_cases, measured_activities):
    figure, _ = render_with_protocol(measured_cases, measured_activities)
    try:
        axes = {axis.get_label(): axis for axis in figure.axes}
        for panel, activity in zip(("c", "d"), measured_activities):
            (first_zero,) = np.flatnonzero(activity.R == 0)[:1]
            expected_prefix_t = np.arange(first_zero)
            prefix = next(
                line
                for line in axes[panel].lines
                if np.array_equal(line.get_xdata(), expected_prefix_t)
                and np.array_equal(line.get_ydata(), activity.R[:first_zero])
            )
            last_positive = np.flatnonzero(activity.R > 0)[-1]
            tail = next(
                line
                for line in axes[panel].lines
                if len(line.get_xdata()) > 2
                and min(line.get_xdata()) >= first_zero
                and max(line.get_xdata()) == last_positive
                and line.get_ydata()[-1] == pytest.approx(0.002)
            )
            assert prefix.get_linestyle() == tail.get_linestyle() == "-"
            assert np.all(np.asarray(tail.get_ydata()) > 0)
            prefix_rgba = to_rgba(prefix.get_color(), prefix.get_alpha())
            tail_rgba = to_rgba(tail.get_color(), tail.get_alpha())
            assert tail_rgba[3] < prefix_rgba[3] or np.linalg.norm(1 - np.array(tail_rgba[:3])) < np.linalg.norm(
                1 - np.array(prefix_rgba[:3])
            )
    finally:
        plt.close(figure)
