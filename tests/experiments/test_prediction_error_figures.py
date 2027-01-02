"""The supplementary comparison keeps the two studies and the two error definitions separate."""

from itertools import product
from types import SimpleNamespace

import pytest

from experiments.paper_theory.evidence import prediction_error_figures as plots
from tests.experiments.test_response_energy_gaps import moving_tables
from theory.relaxation import analysis_grid


def _studies():
    benchmark = moving_tables()
    for table in benchmark.values():
        for row in table:
            row.update(processes=8, confidence_level=0.95)
    p = benchmark["conditional_means"][0]
    common = {k: p[k] for k in ("degree", "recommendations", "population", "dt", "ratio", "alpha")}
    common.update(epsilon=0.4, opinion_tolerance=0.4)
    runs, contrasts = [], []
    histories: list[dict] = []
    grid = analysis_grid(480, interval=5)
    for rule, state, model in product(plots.RULES, range(4), ("micro", "fixed", "moving")):
        case = dict(common, dynamics=rule, initial=state, model=model)
        for policy in ("Random", "Opinion4"):
            for _ in range(8 if model == "micro" else 1):
                runs.append(
                    dict(
                        case,
                        rec=policy,
                        id="task",
                        bins=241,
                        quadrature=33,
                        maximum_tau=480,
                        stop_reason="max_steps" if model == "fixed" else "halt",
                    )
                )
        scale = {"micro": 0.0, "fixed": 1.0, "moving": -1.0}[model]
        contrasts.append(
            dict(
                case,
                share=scale,
                timing_R=-0.7 * scale,
                timing_M=0.4 * scale,
                ref=0.1 * scale,
                d_edge=0.8 * scale,
                remainder=0,
            )
        )
        if model != "micro":
            histories.extend(dict(case, tau=t, rho_error=t * scale, rec="Opinion4") for t in grid)
    tables = dict(relaxation_runs=runs, relaxation_full_contrasts=contrasts, relaxation_area_errors=histories)
    plan = {
        "analysis_protocol": {"relaxation": {"horizon": 480, "interval": 5}},
        "tasks": [{"id": "task", "parameters": p}],
    }
    return SimpleNamespace(plan=plan, rows=tables.get), SimpleNamespace(rows=benchmark.get)


def test_prediction_errors_use_the_full_reference_and_the_display_only_truncates_node_curves(tmp_path, monkeypatch):
    data, benchmark = _studies()
    seen = []
    monkeypatch.setattr(plots, "save_figure", lambda fig, path, **kw: seen.append((path.suffix, fig)))
    result = plots.render(data, benchmark, tmp_path, {"epsilon": 0.4})
    assert [extension for extension, _ in seen] == [".pdf", ".png"]
    assert (tmp_path / "prediction_errors.txt").read_text(encoding="utf-8").strip() == result["caption"]
    assert result["decomposition_cutoff_tau"] == 480
    assert result["benchmark"]["error_rows"] == 72
    assert result["unconverged_predictions"] == 16
    axes = seen[0][1].axes
    assert len(axes) == 8
    assert axes[0].get_xscale() == "symlog"
    assert axes[0].get_xlim() == (0, 100)
    assert axes[0].get_ylim()[0] < -100
    assert axes[2].get_xlim()[1] > 1.4
    assert [line.get_xdata()[0] for line in axes[2].lines if line.get_marker() == "D"] == pytest.approx([0.8, -0.8] * 4)
    assert axes[4].get_yscale() == axes[6].get_yscale() == "log"
    assert len([line for line in axes[5].lines if line.get_marker() == "x"]) == 12


def test_prediction_errors_reject_mismatched_physics_and_unbalanced_full_windows():
    data, benchmark = _studies()
    data.rows("relaxation_full_contrasts")[0]["remainder"] = 0.01
    with pytest.raises(ValueError, match="no tail"):
        plots._inputs(data, benchmark, {})
    data, benchmark = _studies()
    for row in data.rows("relaxation_runs"):
        row["alpha"] *= 2
    with pytest.raises(ValueError, match="no observations match"):
        plots._inputs(data, benchmark, {})


def test_prediction_errors_reject_a_missing_endpoint_beyond_the_display_window():
    data, benchmark = _studies()
    data.rows("relaxation_area_errors").pop()
    with pytest.raises(ValueError, match="complete finite analysis grid"):
        plots._inputs(data, benchmark, {})
