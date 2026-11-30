"""Every original-paper consumer keeps explicit multi-database selection."""

import importlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest


CONSUMERS = (
    ("main_scan.plot", "gradation"),
    ("mechanisms.network_structure.plot", "gradation"),
    ("mechanisms.network_structure.plot_raw", "gradation"),
    ("main_scan.plot_trajectories", "gradation"),
    ("mechanisms.network_structure.grouped_summary", "gradation"),
    ("reposting.natural_evolution.plot_cluster_and_repost", "gradation"),
    ("sensitivity.confidence_boundary.plot", "epsilon"),
    ("mechanisms.network_structure.closure_comparison", "replicate"),
)


class SelectionCaptured(Exception):
    pass


@pytest.mark.parametrize("module,mode", CONSUMERS)
@pytest.mark.parametrize("explicit", [False, True])
def test_original_cli_preserves_repeated_databases_and_environment_selection(
    module, mode, explicit, tmp_path, monkeypatch,
):
    consumer = importlib.import_module(f"experiments.paper.{module}")
    reads = []

    def read(database, **options):
        reads.append((database, options))
        raise SelectionCaptured

    monkeypatch.setattr(consumer, "read_statistics", read)
    environment_databases = [tmp_path / "environment-primary.sqlite", tmp_path / "environment-data1.sqlite"]
    for path in environment_databases:
        path.touch()
    monkeypatch.setenv("EHK_STATS_DATABASES", json.dumps([str(path) for path in environment_databases]))
    arguments = ["--output", str(tmp_path), "--origin", "original-data1", "--origin", "original-data2",
                 "--analysis-id", "selected-analysis", "--analysis-id", "other-analysis"]
    if module == "mechanisms.network_structure.grouped_summary":
        arguments.extend(["--cutoff", ".6"])
    databases = [tmp_path / "primary.sqlite", tmp_path / "data1.sqlite"]
    for path in databases:
        path.touch()
    if explicit:
        for database in databases:
            arguments.extend(["--database", str(database)])
    with pytest.raises(SelectionCaptured):
        consumer.main(arguments)
    assert len(reads) == 1
    selected, options = reads[0]
    if module in ("sensitivity.confidence_boundary.plot", "mechanisms.network_structure.closure_comparison"):
        assert selected == (databases if explicit else None)
    else:
        assert selected == tuple(databases if explicit else environment_databases)
    assert options["mode"] == mode
    assert options["analysis_id"] == ["selected-analysis", "other-analysis"]
    assert tuple(options["origins"]) == ("original-data1", "original-data2")


@pytest.mark.parametrize("module,mode", CONSUMERS)
def test_original_cli_rejects_or_forwards_repeated_input_paths_without_deduplication(module, mode, tmp_path, monkeypatch):
    consumer = importlib.import_module(f"experiments.paper.{module}")
    reads = []

    def read(database, **options):
        reads.append(database)
        raise SelectionCaptured

    monkeypatch.setattr(consumer, "read_statistics", read)
    database = tmp_path / "same.sqlite"
    database.touch()
    arguments = ["--database", str(database), "--database", str(database), "--output", str(tmp_path)]
    if module == "mechanisms.network_structure.grouped_summary":
        arguments.extend(["--cutoff", ".6"])
    if module in ("sensitivity.confidence_boundary.plot", "mechanisms.network_structure.closure_comparison"):
        with pytest.raises(SelectionCaptured):
            consumer.main(arguments)
        assert reads == [[database, database]]
    else:
        with pytest.raises(ValueError, match="duplicate statistics database"):
            consumer.main(arguments)
        assert reads == []


@pytest.mark.parametrize("mode,prefix,basename,panels", [
    ("epsilon", "s_eps", "f_eps_select", 3),
    ("replicate", "s_rep", "f_replicate_zignani", 4),
])
def test_tolerance_and_replication_entries_render_the_combined_readonly_selection(
    mode, prefix, basename, panels, tmp_path, monkeypatch,
):
    from ehk.metrics.protocol import METRIC_REVISION, metric_protocol
    from ehk.analysis.models import AnalysisProtocol
    from ehk.analysis.records import ScenarioStatistics, StatisticsStore

    module = "sensitivity.confidence_boundary.plot" if mode == "epsilon" else "mechanisms.network_structure.closure_comparison"
    consumer = importlib.import_module(f"experiments.paper.{module}")
    databases = [tmp_path / "primary.sqlite", tmp_path / "data1.sqlite"]
    for index, database in enumerate(databases):
        with StatisticsStore(database) as store:
            store.put(ScenarioStatistics(
                name=f"{prefix}_same_name", origin=f"source-{index}", recsys_type="Random",
                tolerance=.1, pathway_integral=.3 + .4 * index,
                last_community_count=2 + 2 * index, last_opinion_peak_count=1 + 2 * index,
                triads=100 + 100 * index, complete=True, endpoint_complement=True,
                metric_revision=METRIC_REVISION), mode=mode, analysis_id=f"analysis-{index}",
                protocol=AnalysisProtocol(metrics=metric_protocol()))
    saved = []

    def save(figure, path):
        try:
            assert len(figure.axes) == panels
            axis = figure.axes[0]
            observed = axis.lines[0].get_ydata()[0] if mode == "epsilon" else axis.patches[0].get_height()
            assert observed == pytest.approx(.5)
            figure.canvas.draw()
            saved.append(Path(path))
        finally:
            plt.close(figure)

    monkeypatch.setattr(consumer, "plt_save_and_close", save)
    consumer.main(["--database", str(databases[0]), "--database", str(databases[1]),
                   "--origin", "source-0", "--origin", "source-1",
                   "--analysis-id", "analysis-0", "--analysis-id", "analysis-1",
                   "--output", str(tmp_path / "rendered")])
    assert saved == [tmp_path / "rendered/figures" / basename]
