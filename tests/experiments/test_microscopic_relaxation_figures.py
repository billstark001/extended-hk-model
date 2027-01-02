"""Publication contracts for the four-start microscopic figure."""

from itertools import product
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pytest

from experiments.paper_theory.__main__ import main
from experiments.paper_theory.evidence import microscopic_relaxation_figures as plots


def _intervals(**metrics):
    row = metrics.copy()
    for key, value in metrics.items():
        row[key + "_lo"] = value - 0.03
        row[key + "_hi"] = value + 0.02
        row[key + "_valid"] = 1000
    return row


def _study():
    case = dict(population=500, epsilon=0.4, ratio=2, model="micro")
    clocks = [
        dict(case, dynamics=rule, initial=i, rec=rec, processes=8, **_intervals(w=w, gap=g))
        for rule, i in product(plots.RULES, plots.STATES)
        for rec, w, g in (("Random", 0.6, -0.4), ("Opinion4", 0.8, 6.0))
    ]
    terms = dict(
        log_replacement=0.2,
        log_post=0.1,
        log_node=1.5,
        share=-0.2,
        timing_R=0.1,
        timing_M=0.9,
        drop=1.2,
        remainder=0,
        ref=0.01,
        d_edge=0.81,
    )
    changes = [dict(case, dynamics=rule, initial=i, **terms) for rule, i in product(plots.RULES, plots.STATES)]
    means = [
        dict(
            case,
            dynamics=rule,
            initials=4,
            **_intervals(**terms, w_random=0.6, w_opinion=0.8, gap_random=-0.4, gap_opinion=6.0),
        )
        for rule in plots.RULES
    ]
    tables = dict(relaxation_full_clocks=clocks, relaxation_full_contrasts=changes, relaxation_full_means=means)
    protocol = dict(bootstrap_samples=1000, confidence_level=0.95, relaxation=dict(horizon=480, smoke=False))
    return SimpleNamespace(plan={"analysis_protocol": protocol}, rows=tables.get)


def test_micro_only_and_reversed_drop_interval(monkeypatch, tmp_path):
    study = _study()
    study.rows("relaxation_full_contrasts").append(dict(model="moving", epsilon=0.4, drop=10))
    figures = []
    monkeypatch.setattr(plots, "save_list_figure", lambda fig, stem: figures.append(fig))
    result = plots.render(study, tmp_path, {"epsilon": 0.4})
    (fig,) = figures
    plt.close(fig)
    assert result["decomposition_cutoff_tau"] == 480
    assert (tmp_path / "microscopic_relaxation.txt").read_text(encoding="utf-8").strip() == result["caption"]
    assert len(fig.axes) == 8
    assert all(not ax.get_xticklabels() for ax in fig.axes[:4])
    assert [label.get_text() for label in fig.axes[5].get_xticklabels()] == ["0", "1", "2", "3", "Mean"]
    assert fig.axes[2].get_ylim() == fig.axes[6].get_ylim()
    assert fig.axes[2].get_ylim()[1] > 6.02
    for ax in fig.axes[::4]:
        (caps,) = [line for line in ax.lines if line.get_marker() == "_"]
        assert caps.get_ydata() == pytest.approx([-1.22, -1.17])
        assert [bar.get_height() for bar in ax.patches] == pytest.approx([0.2, 0.1, -1.5])
    for ax in fig.axes[3::4]:
        assert len(ax.patches) == 3
        (net,) = [line for line in ax.lines if line.get_marker() == "D"]
        assert net.get_ydata() == pytest.approx([0.81])


def test_microscopic_states_and_bootstrap_must_be_complete():
    study = _study()
    clocks = study.rows("relaxation_full_clocks")
    clocks[0]["gap_valid"] -= 1
    with pytest.raises(ValueError, match="bootstrap"):
        plots._inputs(study, {})
    clocks.pop()
    with pytest.raises(ValueError, match="both policies"):
        plots._inputs(study, {})


@pytest.mark.parametrize("flags", [("--figure", "prediction_errors"), ("--benchmark-dir", "other")])
def test_benchmark_and_supplement_are_requested_together(flags, capsys):
    with pytest.raises(SystemExit):
        main(["plot", "--run-dir", "unused", *flags])
    assert "--benchmark-dir and --figure prediction_errors" in capsys.readouterr().err
