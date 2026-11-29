"""Figure readers require explicit compatible sources and declared design scopes."""

from dataclasses import replace

import numpy as np
import pytest
from experiments.paper.analysis.models import AnalysisProtocol
from ehk.metrics.protocol import METRIC_REVISION, metric_protocol

from experiments.paper.analysis.records import ScenarioStatistics, StatisticsStore
from experiments.paper.analysis.selection import is_high_iw, is_low_iw, read_statistics


@pytest.fixture(autouse=True)
def clear_source_selection(monkeypatch):
    for key in ("EHK_STATS_ORIGIN", "EHK_STATS_ORIGINS", "EHK_STATS_DATABASES", "EHK_ANALYSIS_ID"):
        monkeypatch.delenv(key, raising=False)


def _record(name="s_grad_fixture", *, origin="raw-a", history=0, value=0.4):
    return ScenarioStatistics(
        name=name,
        origin=origin,
        tolerance=0.45,
        decay=0.05,
        rewiring=0.05,
        repost_rate=0.0,
        recsys_type="OpinionM9",
        post_retain_count=history,
        pathway_integral=value,
        x_indices=np.array([0, 8]),
        p_index=np.array([0.0, 0.8]),
        h_index=np.array([0.0, 0.5]),
        complete=True,
        metric_revision=METRIC_REVISION,
        endpoint_complement=True,
    )


def test_figure_selection_requires_revision_and_origin_when_ambiguous(tmp_path, monkeypatch):
    monkeypatch.delenv("EHK_ANALYSIS_ID", raising=False)
    monkeypatch.delenv("EHK_STATS_ORIGIN", raising=False)
    database = tmp_path / "stats.sqlite"
    with StatisticsStore(database) as store:
        for origin, revision in (("raw-a", "r1"), ("raw-a", "r2"), ("raw-b", "r2")):
            store.put(_record(origin=origin), analysis_id=revision, mode="gradation", protocol=AnalysisProtocol(metrics=metric_protocol()))
        store.put(_record("s_eps_fixture"), analysis_id="epsilon-r1", mode="epsilon", protocol=AnalysisProtocol(metrics=metric_protocol()))
    with pytest.raises(ValueError, match="multiple analysis revisions"):
        read_statistics(database, mode="gradation")
    with pytest.raises(ValueError, match="multiple source datasets"):
        read_statistics(database, mode="gradation", analysis_id="r2")
    rows = read_statistics(database, mode="gradation", analysis_id="r2", origin="raw-a")
    assert len(rows) == 1 and rows[0].analysis_id == "r2"
    np.testing.assert_array_equal(rows[0].p_index, [0.0, 0.8])


def test_disjoint_partial_sources_are_not_silently_pooled(tmp_path):
    database = tmp_path / "partial.sqlite"
    with StatisticsStore(database) as store:
        store.put(_record("s_grad_a", origin="raw-a"), analysis_id="r1", mode="gradation", protocol=AnalysisProtocol(metrics=metric_protocol()))
        store.put(_record("s_grad_b", origin="raw-b"), analysis_id="r1", mode="gradation", protocol=AnalysisProtocol(metrics=metric_protocol()))
    with pytest.raises(ValueError, match="multiple source datasets"):
        read_statistics(database, mode="gradation", analysis_id="r1")


def test_explicit_multiple_sources_preserve_same_name_runs_and_environment(tmp_path, monkeypatch):
    database = tmp_path / "combined.sqlite"
    with StatisticsStore(database) as store:
        for origin in ("raw-a", "raw-b", "unselected"):
            store.put(_record(origin=origin), analysis_id="r1", mode="gradation",
                      protocol=AnalysisProtocol(metrics=metric_protocol()))
    rows = read_statistics(database, mode="gradation", origins=("raw-a", "raw-b"), analysis_id="r1")
    assert sorted((row.origin, row.name) for row in rows) == [
        ("raw-a", "s_grad_fixture"), ("raw-b", "s_grad_fixture")]
    monkeypatch.setenv("EHK_STATS_ORIGINS", "raw-a, raw-b")
    assert len(read_statistics(database, mode="gradation", analysis_id="r1")) == 2
    # An explicit one-source request overrides the environment.
    assert len(read_statistics(database, mode="gradation", origin="raw-a", analysis_id="r1")) == 1
    monkeypatch.setenv("EHK_STATS_ORIGIN", "raw-a")
    with pytest.raises(ValueError, match="not both"):
        read_statistics(database, mode="gradation", analysis_id="r1")


@pytest.mark.parametrize("origins, message", [
    ((), "nonempty"), (("raw-a", ""), "nonempty"),
    (("raw-a", "raw-a"), "duplicate"), (("raw-a", "missing"), "no matching"),
    ("raw-a", "not a string"),
])
def test_multiple_sources_reject_incomplete_or_ambiguous_requests(tmp_path, origins, message):
    database = tmp_path / "selection.sqlite"
    with StatisticsStore(database) as store:
        store.put(_record(), analysis_id="r1", mode="gradation", protocol=AnalysisProtocol(metrics=metric_protocol()))
    with pytest.raises(ValueError, match=message):
        read_statistics(database, mode="gradation", origins=origins)


def test_multiple_sources_reject_same_revision_with_incompatible_protocols(tmp_path):
    database = tmp_path / "protocol.sqlite"
    protocol = AnalysisProtocol(metrics=metric_protocol())
    with StatisticsStore(database) as store:
        store.put(_record(origin="raw-a"), analysis_id="r1", mode="gradation", protocol=protocol)
        store.put(_record(origin="raw-b"), analysis_id="r1", mode="gradation",
                  protocol=replace(protocol, active_threshold=.5))
    with pytest.raises(ValueError, match="incompatible recorded analysis protocols"):
        read_statistics(database, mode="gradation", origins=("raw-a", "raw-b"))


def test_multiple_databases_pool_measurements_and_preserve_execution_provenance(tmp_path, monkeypatch):
    import hashlib
    import json

    databases = [tmp_path / "data 1.sqlite", tmp_path / "primary.sqlite"]
    protocol = AnalysisProtocol(metrics=metric_protocol(), active_threshold=.98, extra_statistics="backdrop")
    for index, database in enumerate(databases):
        with StatisticsStore(database) as store:
            store.put(_record(origin=f"raw-{index}"), analysis_id=f"revision-{index}", mode="gradation",
                      protocol=replace(protocol, analysis_sources={"analysis.py": str(index)},
                                       binding_sources={"codec.py": str(index)},
                                       skip_existing=f"resume-{index}"))
    hashes = [hashlib.sha256(database.read_bytes()).hexdigest() for database in databases]
    rows = read_statistics(databases, mode="gradation", origins=("raw-0", "raw-1"))
    assert [(row.origin, row.analysis_id) for row in rows] == [("raw-0", "revision-0"), ("raw-1", "revision-1")]
    assert [row.protocol.analysis_sources for row in rows] == [{"analysis.py": "0"}, {"analysis.py": "1"}]
    monkeypatch.setenv("EHK_STATS_DATABASES", json.dumps([str(path) for path in databases]))
    assert len(read_statistics(mode="gradation", origins=("raw-0", "raw-1"))) == 2
    # A source can be selected wherever it lives; other input files may lack it.
    assert len(read_statistics(mode="gradation", origin="raw-1")) == 1
    assert len(read_statistics(databases[0], mode="gradation", origin="raw-0")) == 1
    assert hashes == [hashlib.sha256(database.read_bytes()).hexdigest() for database in databases]


def test_duplicate_raw_runs_across_databases_are_never_deduplicated(tmp_path):
    databases = [tmp_path / "a.sqlite", tmp_path / "b.sqlite"]
    for index, database in enumerate(databases):
        with StatisticsStore(database) as store:
            store.put(_record(), analysis_id=f"revision-{index}", mode="gradation",
                      protocol=AnalysisProtocol(metrics=metric_protocol()))
    with pytest.raises(ValueError, match="duplicate source identities.*a.sqlite.*b.sqlite"):
        read_statistics(databases, mode="gradation")
    assert len(read_statistics(databases, mode="gradation", analysis_id="revision-1")) == 1


def test_explicit_multiple_analysis_ids_exclude_duplicate_old_receipts(tmp_path):
    databases = [tmp_path / "primary.sqlite", tmp_path / "data1.sqlite"]
    protocol = AnalysisProtocol(metrics=metric_protocol())
    with StatisticsStore(databases[0]) as store:
        for revision in ("old", "official-primary"):
            store.put(_record(origin="raw-primary"), analysis_id=revision, mode="gradation", protocol=protocol)
    with StatisticsStore(databases[1]) as store:
        for index in range(2):
            store.put(_record(name=f"run-{index}", origin="raw-data1"), analysis_id=f"data1-part-{index}",
                      mode="gradation", protocol=protocol)
    selection = ["official-primary", "data1-part-0", "data1-part-1"]
    rows = read_statistics(databases, mode="gradation", origins=("raw-primary", "raw-data1"), analysis_id=selection)
    assert len(rows) == 3
    assert {row.analysis_id for row in rows} == set(selection)
    with pytest.raises(ValueError, match="no matching statistics.*absent"):
        read_statistics(databases, mode="gradation", origins=("raw-primary", "raw-data1"), analysis_id=selection + ["absent"])


@pytest.mark.parametrize("selection", [[], "", ["r1", "r1"], ["r1", None]])
def test_invalid_explicit_analysis_selections_are_rejected(tmp_path, selection):
    with pytest.raises(ValueError, match="nonempty analysis IDs|duplicate requested analysis IDs"):
        read_statistics(tmp_path / "not-opened.sqlite", mode="gradation", analysis_id=selection)


@pytest.mark.parametrize("change", [
    {"active_threshold": .5}, {"versions": {"numpy": "different"}},
    {"common_statistics": ("different",)}, {"metadata_source": "different"},
    {"extra_statistics": "different"},
])
def test_multiple_databases_reject_incompatible_measurements(tmp_path, change):
    databases = [tmp_path / "a.sqlite", tmp_path / "b.sqlite"]
    protocol = AnalysisProtocol(metrics=metric_protocol())
    for index, database in enumerate(databases):
        with StatisticsStore(database) as store:
            store.put(_record(origin=f"raw-{index}"), analysis_id=f"revision-{index}", mode="gradation",
                      protocol=replace(protocol, **change) if index else protocol)
    with pytest.raises(ValueError, match="incompatible recorded analysis protocols"):
        read_statistics(databases, mode="gradation", origins=("raw-0", "raw-1"))


def test_invalidated_source_statistics_cannot_be_used_in_a_figure(tmp_path):
    database = tmp_path / "stale.sqlite"
    row = _record()
    row.complete, row.stale = False, True
    with StatisticsStore(database) as store:
        store.put(row, analysis_id="r1", mode="gradation", protocol=AnalysisProtocol(metrics=metric_protocol()))
    with pytest.raises(ValueError, match="stale or incomplete"):
        read_statistics(database, mode="gradation")


def test_missing_recorded_convention_is_not_assigned_a_default(tmp_path):
    database = tmp_path / "missing-protocol.sqlite"
    row = _record()
    row.endpoint_complement = None
    with StatisticsStore(database) as store:
        store.put(row, analysis_id="r1", mode="gradation")
    with pytest.raises(ValueError, match="obsolete or missing metric protocol"):
        read_statistics(database, mode="gradation")


def test_main_and_raw_pool_original_design_but_keep_explicit_history_controls():
    from experiments.paper.main_scan.plot import create_heatmap_evaluator
    from experiments.paper.pathway_index.bar_plot import summarize_bar
    from experiments.paper.pathway_index.plot_raw import k_filters_1, k_filters_2

    rows = [
        _record(f"s_grad_fixture_{history}", history=history, value=value)
        for history, value in ((0, 0.2), (2, 0.7), (6, 1.2))
    ]
    mean, _ = create_heatmap_evaluator(rows, "OpinionM9")(lambda row: row.pathway_integral)
    assert np.count_nonzero(np.isfinite(mean)) == 1
    assert mean[np.isfinite(mean)].item() == pytest.approx(0.7)
    mean_zero, _ = create_heatmap_evaluator(rows, "OpinionM9", history_scope="zero")(lambda row: row.pathway_integral)
    assert mean_zero[np.isfinite(mean_zero)].item() == 0.2
    summary = summarize_bar(rows, k_filters_1[2], lambda row: row.pathway_integral)
    assert summary.mean == pytest.approx(.7) and summary.count == 3
    for filters, expected in ((k_filters_2[1], 0.7), (k_filters_2[2], 1.2)):
        summary = summarize_bar(rows, filters, lambda row: row.pathway_integral)
        assert summary.mean == expected and summary.std == 0 and summary.count == 1


def test_grouped_figures_require_explicit_descriptive_cutoff(monkeypatch):
    monkeypatch.delenv("EHK_IW_CUTOFF", raising=False)
    with pytest.raises(ValueError, match="set EHK_IW_CUTOFF"):
        is_low_iw(_record())
    monkeypatch.setenv("EHK_IW_CUTOFF", "0.6")
    assert is_low_iw(_record(value=-0.1))
    assert is_high_iw(_record(value=0.6))
    assert is_high_iw(_record(value=1.4))
    assert not is_low_iw(_record(value=float("nan")))
    assert not is_high_iw(_record(value=None))
