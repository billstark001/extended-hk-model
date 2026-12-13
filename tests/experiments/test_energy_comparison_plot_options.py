"""Plot options use authenticated scalar curves rather than derived metric columns."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.paper_theory import __main__ as cli
from experiments.paper_theory.evidence import figures, rate_grid_plots
from experiments.paper_theory.study import TheoryStudy


def numerical_data():
    parameters = {"epsilon": .4, "opinion_tolerance": .4, "opinion_method": "measure", "alpha": .02,
                  "ratio": 2., "quadrature": 33, "dt": 1., "horizon": 480.}
    tasks = {name: {"id": name, "kind": "measure", "parameters": {**parameters, "bins": bins}}
             for name, bins in (("coarse", 81), ("reference", 241), ("other", 161))}
    tasks["other"]["parameters"]["alpha"] = .04
    cases = {"coarse": {"tau": np.array([0., 2.]), "node_energy": np.array([2., 3.])},
             "reference": {"tau": np.array([0., 3.]), "node_energy": np.array([2., 2.])},
             "other": {"tau": np.array([0., .5]), "node_energy": np.array([2., 20.])}}
    rows = [{"id": name, "reference_id": "reference", "channel": "node", "horizon": .5,
             "reference_bins": 241, "reference_quadrature": 33, "reference_dt": 1.,
             "peak_agreement": "different_peaks" if name == "coarse" else "same_peaks"}
            for name in tasks]
    loaded = []

    def case(task, *, fields):
        assert fields is False
        loaded.append(task["id"])
        return cases[task["id"]]

    return SimpleNamespace(rows=lambda name, epsilon: rows,
                           bundle=SimpleNamespace(tasks=tasks, case=case)), loaded


def capture_numerical(monkeypatch):
    result = {}

    def draw(rows, epsilon, **options):
        result.update(rows=rows, epsilon=epsilon, options=options)
        return None, "caption", {}

    monkeypatch.setattr(rate_grid_plots, "draw_numerical_controls", draw)
    monkeypatch.setattr(figures, "finish", lambda *args: None)
    return result


def test_numerical_wrapper_recomputes_legacy_typed_rows_and_derives_one_selected_window(monkeypatch, tmp_path):
    data, loaded = numerical_data()
    captured = capture_numerical(monkeypatch)
    metadata = figures.numerical_controls(data, None, tmp_path, {}, window_policy="common_observed")
    assert set(loaded) == {"coarse", "reference"}
    assert captured["options"]["comparison_horizon"] == 2.
    row, = [row for row in captured["rows"] if row["id"] == "coarse"]
    assert row["horizon"] == 480.
    assert row["integrated_absolute_gap"] == 1.
    assert row["relative_mean_absolute_gap"] == .25  # Calculation never multiplies by100.
    assert row["peak_agreement"] == "different_peaks"
    assert metadata["comparison_horizon_selection"] == "common_observed_endpoint"


def test_numerical_wrapper_keeps_explicit_uncovered_window_and_raw_metric(monkeypatch, tmp_path):
    data, _ = numerical_data()
    captured = capture_numerical(monkeypatch)
    metadata = figures.numerical_controls(data, .4, tmp_path, {}, comparison_metric="integrated_absolute_gap",
                                        comparison_horizon=3., window_policy="common_observed")
    row, = [row for row in captured["rows"] if row["id"] == "coarse"]
    assert row["coverage_status"] == "insufficient_time_coverage"
    assert np.isnan(row["integrated_absolute_gap"])
    assert row["comparison_horizon_tau"] == 3.
    assert captured["options"]["comparison_metric"] == "integrated_absolute_gap"
    assert metadata["comparison_horizon_selection"] == "explicit"


def test_numerical_wrapper_defaults_to_pairwise_later_endpoints_with_explicit_hold_metadata(monkeypatch, tmp_path):
    data, loaded = numerical_data()
    captured = capture_numerical(monkeypatch)
    metadata = figures.numerical_controls(data, None, tmp_path, {})
    row, = [row for row in captured["rows"] if row["id"] == "coarse"]
    assert set(loaded) == {"coarse", "reference"}
    assert captured["options"]["window_policy"] == "pair_max_last_value"
    assert captured["options"]["comparison_horizon"] is None
    assert row["comparison_horizon_tau"] == 3.
    assert row["observed_coverage_status"] == "last_value_extended"
    assert row["held_duration_tau"] == 1.
    assert row["integrated_absolute_gap"] == 2.
    assert row["relative_mean_absolute_gap"] == pytest.approx(1 / 3)
    assert metadata["comparison_horizon_selection"] == "pair_observed_max_last_value"


def test_plot_cli_forwards_comparison_options_outside_physical_selectors(tmp_path, monkeypatch):
    captured = {}
    (tmp_path / "plan.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(figures, "plot", lambda directory, output, **options: captured.update(options))
    cli.main(["plot", "--run-dir", str(tmp_path), "--figure", "scaling",
              "--comparison-metric", "integrated_absolute_gap", "--comparison-horizon", "480",
              "--comparison-window-policy", "common_observed"])
    assert captured["comparison_metric"] == "integrated_absolute_gap"
    assert captured["comparison_horizon"] == 480.
    assert captured["window_policy"] == "common_observed"
    assert captured["parameters"] is None


@pytest.mark.parametrize("horizon", ["0", "-1", "nan", "inf"])
def test_plot_cli_rejects_invalid_comparison_windows(tmp_path, horizon):
    with pytest.raises(SystemExit):
        cli.main(["plot", "--run-dir", str(tmp_path), "--comparison-horizon", horizon])


def test_comparison_options_are_rejected_outside_plot_run_resume(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["analyze", "--run-dir", str(tmp_path), "--comparison-metric", "integrated_absolute_gap"])


def test_explicit_horizon_cannot_silently_override_the_default_pairwise_policy(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["plot", "--run-dir", str(tmp_path), "--comparison-horizon", "480"])


def test_comparison_options_do_not_change_legacy_figure_dispatch(tmp_path, monkeypatch):
    class LegacyPathReached(Exception):
        pass

    def legacy_data(directory):
        raise LegacyPathReached

    monkeypatch.setattr("common.experiments.plans.read_plan", lambda path: {"profile": "main_smoke"})
    monkeypatch.setattr("experiments.paper_theory.evidence.publication.plot",
                        lambda *args, **kwargs: pytest.fail("comparison options changed the figure collection"))
    monkeypatch.setattr(figures, "Analysis", legacy_data)
    with pytest.raises(LegacyPathReached):
        figures.plot(tmp_path, comparison_metric="integrated_absolute_gap", comparison_horizon=2.,
                     window_policy="common_observed")


def test_workflow_plot_callback_preserves_comparison_options(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(figures, "plot", lambda directory, **options: captured.update(options))
    arguments = SimpleNamespace(profile="scaling", concurrency=1, comparison_metric="integrated_absolute_gap",
                                comparison_horizon=159.8, figures=["scaling"], window_policy="common_observed")
    study = TheoryStudy(arguments, tmp_path, tmp_path / "build", tmp_path, tmp_path)
    study.workflow().dispatch("plot")
    assert captured["comparison_metric"] == "integrated_absolute_gap"
    assert captured["comparison_horizon"] == 159.8
    assert captured["window_policy"] == "common_observed"
