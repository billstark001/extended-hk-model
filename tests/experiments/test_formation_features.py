"""Scientific cohort, display and standalone-data contract for Figure 5."""

import hashlib
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import numpy as np
import pytest

from ehk.analysis.models import AnalysisProtocol
from ehk.analysis.records import ScenarioStatistics, StatisticsStore
from ehk.metrics.protocol import METRIC_REVISION, metric_protocol
from experiments.paper.mechanisms.network_structure import formation_features as figure5

RECOMMENDATIONS = (("StructureM9", 0), ("OpinionM9", 0),
                   ("OpinionM9", 2), ("OpinionM9", 6))
POSTS = (0., .1, .25, .5)


def row(name, *, policy="StructureM9", kh=0, p=0., iw=.4, peaks=2,
        attainment=2., reached=True, event_count=10):
    terminal = attainment + 2
    return ScenarioStatistics(
        name=f"s_grad_{name}", origin="fixture", analysis_id="fixture-v6",
        recsys_type=policy, post_retain_count=kh, repost_rate=p,
        pathway_integral=iw, last_opinion_peak_count=peaks,
        step=int(terminal), active_step=int(terminal),
        x_indices=np.array([0., attainment, terminal]),
        g_index=np.array([0., .8, 1.]) if reached else np.array([0., .4, .6]),
        event_count=event_count, event_step_mean=1., triads=100,
        complete=True, metric_revision=METRIC_REVISION, endpoint_complement=True,
    )


def complete_cohort():
    return [row(f"{policy}_{kh}_{p}_{iw}", policy=policy, kh=kh, p=p,
                iw=iw, attainment=2+ci+pi+gi)
            for ci, (policy, kh) in enumerate(RECOMMENDATIONS)
            for pi, p in enumerate(POSTS)
            for gi, iw in enumerate((.4, .8))]


def test_attainment_keeps_unreached_denominator_and_uses_mean_not_median():
    rows = [row("short-a"), row("short-b"), row("slow", attainment=20),
            row("unreached", reached=False), row("consensus", peaks=1, event_count=50)]
    _, features, attainment = figure5.collect(rows, .6)
    cell = attainment.iloc[0]
    assert len(attainment) == 1
    assert cell.n_runs == 4
    assert cell.n_observed == 3
    assert cell.n_unreached == 1
    assert cell["mean"] == pytest.approx(8.)
    assert cell.population_std == pytest.approx(np.sqrt(72.))
    counts = features[features.metric == "rewiring_events"].iloc[0]
    assert counts.n_runs == 5
    assert counts["mean"] == 18
    assert "subjective_index_auc" not in set(features.metric)


def test_initial_attainment_and_first_upcrossing_survive_nonmonotone_values():
    initial = row("initial")
    initial.g_index = np.array([.8, .2, 1.])
    nonmonotone = row("nonmonotone")
    nonmonotone.x_indices = np.array([0., 2., 4., 8.])
    nonmonotone.g_index = np.array([0., 1., .1, 1.])
    nonmonotone.step = nonmonotone.active_step = 8
    _, _, attainment = figure5.collect([initial, nonmonotone], .6)
    assert attainment.iloc[0]["mean"] == pytest.approx(.8)
    assert attainment.iloc[0].population_std == pytest.approx(.8)


def test_all_histories_share_pathway_style_and_legend_has_no_data(tmp_path, monkeypatch):
    _, features, attainment = figure5.collect(complete_cohort(), .6)
    figures = []
    original_close = figure5.plt.close

    def remember(fig=None):
        if hasattr(fig, "axes"):
            figures.append(fig)

    monkeypatch.setattr(figure5.plt, "close", remember)
    try:
        plotted = figure5.render_main(features, attainment, tmp_path)
        assert len(plotted) == 112
        assert Counter(plotted.panel) == {"a": 16, "b": 16, "c": 16, "d": 32, "e": 32}
        assert len(figures) == 1
        fig = figures[0]
        assert len(fig.axes) == 6
        assert not fig.axes[5].axison
        assert not fig.axes[5].lines
        assert not any("AUC" in axis.get_ylabel() for axis in fig.axes)
        for axis in fig.axes[3:5]:
            curves = [line for line in axis.lines
                      if line.get_marker() == "o" and len(line.get_xdata()) == 4]
            assert len(curves) == 8
            assert len({mcolors.to_rgba(line.get_color()) for line in curves}) == 4
            for line in curves:
                face = mcolors.to_rgba(line.get_markerfacecolor())
                assert line.get_linestyle() == ("--" if face == mcolors.to_rgba("white") else "-")
        assert (tmp_path / "grad_index_interpret.pdf").stat().st_size > 1000
        assert (tmp_path / "grad_index_interpret.png").stat().st_size > 1000
    finally:
        for fig in figures:
            original_close(fig)


def test_cli_renders_from_data_with_no_paper_checkout_on_import_path(tmp_path):
    import smp_bindings

    database = tmp_path / "stats.sqlite"
    with StatisticsStore(database) as store:
        for record in complete_cohort():
            store.put(record, mode="gradation", analysis_id="fixture-v6",
                      protocol=AnalysisProtocol(metrics=metric_protocol(endpoint_complement=True)))
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    model_root = Path(__file__).resolve().parents[2]
    dependencies = Path(smp_bindings.__file__).resolve().parent.parent
    audit_directory = tmp_path / "import-audit"
    audit_directory.mkdir()
    (audit_directory / "sitecustomize.py").write_text(
        "import os, sys\n"
        "def deny_paper_checkout(event, args):\n"
        "    if event in ('open', 'os.listdir', 'os.scandir') and args:\n"
        "        path = args[0]\n"
        "        if isinstance(path, (str, bytes, os.PathLike)) and 'extended-hk-model-paper' in os.fsdecode(path):\n"
        "            raise RuntimeError('Figure 5 attempted to access the unavailable paper checkout')\n"
        "sys.addaudithook(deny_paper_checkout)\n"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        map(str, (audit_directory, model_root, model_root / "src", dependencies)))
    environment["MPLBACKEND"] = "Agg"
    environment["PYTHONNOUSERSITE"] = "1"
    isolated = tmp_path / "empty-working-directory"
    isolated.mkdir()
    output = tmp_path / "figure-output"
    result = subprocess.run(
        [sys.executable, "-m", "experiments.paper.mechanisms.network_structure.formation_features",
         "--database", str(database), "--origin", "fixture", "--output", str(output)],
        cwd=isolated, env=environment, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (output / "figures/grad_index_interpret.pdf").stat().st_size > 1000
    assert (output / "figures/grad_index_interpret.png").stat().st_size > 1000
    assert (output / "figure5_sources.json").is_file()
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before
