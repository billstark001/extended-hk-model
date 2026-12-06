"""Scientific selection and contour checks for the revised saved-statistics figure."""

import csv
import hashlib
import json
import math
import os
import shutil
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from ehk.analysis.models import AnalysisProtocol
from ehk.analysis.records import ScenarioStatistics, StatisticsStore
from ehk.metrics.protocol import METRIC_REVISION, metric_protocol
from experiments.paper.main_scan import figure3, plot, tv_boundaries, tv_facets, tv_threshold_comparison, tv_thresholds


def row(name="s_grad_fixture", origin="data1"):
    return ScenarioStatistics(
        name=name,
        origin=origin,
        tolerance=0.45,
        decay=0.05,
        rewiring=0.05,
        repost_rate=0.0,
        recsys_type="StructureM9",
        post_retain_count=0,
        pathway_integral=0.4,
        p_backdrop=1.2,
        last_opinion_peak_count=1,
        complete=True,
        metric_revision=METRIC_REVISION,
        endpoint_complement=True,
    )


def test_scalar_reader_preserves_snapshot_and_does_not_decode_irrelevant_arrays(tmp_path):
    database = tmp_path / "stats.sqlite"
    protocol = AnalysisProtocol(metrics=metric_protocol())
    with StatisticsStore(database) as store:
        store.put(replace(row(), p_backdrop=np.nan), analysis_id="one", mode="gradation", protocol=protocol)
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute(
            "UPDATE documents SET body=json_set(body,'$.p_index',json(?))",
            (json.dumps({"$numpy_npy_zlib": "deliberately not an array"}),),
        )
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    records = figure3.read_scalar_statistics([database], origins=["data1"])
    assert len(records) == 1 and records[0].pathway_integral == 0.4
    assert records[0].p_index is None
    assert math.isnan(records[0].p_backdrop)
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before
    assert not (tmp_path / "stats.sqlite-wal").exists()
    assert not (tmp_path / "stats.sqlite-shm").exists()


def test_scalar_reader_requires_compatible_explicit_pooling(tmp_path):
    database = tmp_path / "stats.sqlite"
    protocol = AnalysisProtocol(metrics=metric_protocol())
    with StatisticsStore(database) as store:
        store.put(row(origin="a"), analysis_id="one", mode="gradation", protocol=protocol)
        store.put(
            row(origin="b"), analysis_id="two", mode="gradation", protocol=replace(protocol, active_threshold=0.5)
        )
    with pytest.raises(ValueError, match="explicit --origin"):
        figure3.read_scalar_statistics([database])
    with pytest.raises(ValueError, match="incompatible recorded"):
        figure3.read_scalar_statistics([database], origins=["a", "b"])
    assert len(figure3.read_scalar_statistics([database], origins=["a"])) == 1


def test_contours_use_log_q_and_keep_ambiguous_crossings_unestimated():
    status, crossing = figure3.contour_crossing([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9], 0.5)
    assert status == "interpolated" and crossing == pytest.approx(math.sqrt(0.05 * 0.1))
    assert figure3.contour_crossing(np.ones(8), 0.5) == ("below_q_range", None)
    assert figure3.contour_crossing(np.zeros(8), 0.5) == ("above_q_range", None)
    assert figure3.contour_crossing([0, 1, 0, 1, 0, 0, 0, 0], 0.5) == ("multiple_upcrossings", None)
    assert figure3.contour_crossing([0, 0, np.nan, 1, 1, 1, 1, 1], 0.5) == ("missing_cell", None)


@pytest.mark.parametrize(
    "scope,expected_crossing,expected_n",
    [("zero", math.sqrt(0.01 * 0.03), 1), ("original-design", math.sqrt(0.05 * 0.1), 6)],
)
def test_history_pooling_uses_run_weights_and_preserves_design_in_bootstrap(scope, expected_crossing, expected_n):
    records = []
    for q, base in zip(figure3.GRID, np.arange(1, 9) / 10):
        for history, repeats, offset in [(0, 1, 0.2), (2, 3, 0), (6, 2, -0.1)]:
            for repeat in range(repeats):
                records.append(
                    replace(
                        row(),
                        recsys_type="OpinionM9",
                        rewiring=q,
                        post_retain_count=history,
                        name=f"s_grad_{q}_{history}_{repeat}",
                        pathway_integral=base + offset,
                    )
                )
    contours = figure3.initial_activity_contours(records, p=0, cutoff=0.45, replicates=256, seed=1, history_scope=scope)
    case = next(case for case in contours if case["policy"] == "OpinionM9" and case["alpha"] == 0.05)
    assert case["n_by_q"] == [expected_n] * 8
    assert case["q_star"] == pytest.approx(expected_crossing)
    # Values are constant within history strata, so a fixed design has no bootstrap spread.
    assert case["q_ci_conditional_low"] == pytest.approx(expected_crossing)
    assert case["q_ci_conditional_high"] == pytest.approx(expected_crossing)
    assert case["bootstrap_estimable_fraction"] == 1
    if scope == "original-design":
        assert case["n_by_q_by_history"] == {"0": [1] * 8, "2": [3] * 8, "6": [2] * 8}


def test_right_panel_keeps_six_heatmaps_and_uses_its_own_coordinates():
    metric = plot.HeatmapMetric(lambda r: r.pathway_integral, "$I_w$", plot.IW_SCALE, plot.IW_DIFFERENCE_SCALE)

    def right(axis):
        axis.set(xscale="log", yscale="log")
        axis.plot([0.03, 0.1], [0.01, 0.05])

    fig = plot.plot_combined_heatmaps(
        [row()], [metric, metric], with_std=False, history_scope="zero", right_panel=right
    )
    try:
        assert len([axis for axis in fig.axes if axis.images]) == 6
        assert fig.axes[-1].get_xscale() == fig.axes[-1].get_yscale() == "log"
        assert not fig.axes[-1].yaxis_inverted()
        fig.canvas.draw()
        box = fig.axes[-1].get_window_extent()
        assert box.width == pytest.approx(box.height)
        assert fig.axes[-1].get_position().x0 > max(axis.get_position().x1 for axis in fig.axes if axis.images)
    finally:
        plt.close(fig)


def test_all_receipts_survive_tree_copy_and_different_cwd(tmp_path, monkeypatch):
    monkeypatch.delenv("EHK_CATALOG", raising=False)
    monkeypatch.delenv("EHK_PATH_MAP", raising=False)
    original = tmp_path / "original"
    inputs = original / "inputs"
    inputs.mkdir(parents=True)
    database = inputs / "stats.sqlite"
    protocol = AnalysisProtocol(metrics=metric_protocol())
    with StatisticsStore(database) as store:
        for policy, histories in [("StructureM9", [0]), ("OpinionM9", [0, 2, 6])]:
            for history in histories:
                for p in tv_facets.REPOST_RATES:
                    for i, alpha in enumerate(figure3.GRID):
                        for j, q in enumerate(figure3.GRID):
                            record = replace(
                                row(),
                                name=f"s_grad_{policy}_{history}_{p}_{alpha}_{q}",
                                recsys_type=policy,
                                post_retain_count=history,
                                repost_rate=p,
                                decay=alpha,
                                rewiring=q,
                                pathway_integral=0.1 + 0.8 * j / 7 + 0.01 * history,
                                p_backdrop=2 - 0.9 * j / 7 + 0.2 * i / 7 + 0.01 * history,
                            )
                            store.put(record, analysis_id="one", mode="gradation", protocol=protocol)
    calibration = inputs / "calibration.csv"
    with calibration.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["epsilon", "k_n", "k_r", "n", "alpha", "q", "policy", "metric", "mean", "repeats"]
        )
        writer.writeheader()
        for policy in figure3.POLICIES:
            for metric, value in [("h", 0.9), ("m", 0.1)]:
                writer.writerow(
                    dict(
                        epsilon=0.45,
                        k_n=15,
                        k_r=10,
                        n=500,
                        alpha=0.05,
                        q=0.05,
                        policy=policy,
                        metric=metric,
                        mean=value,
                        repeats=8,
                    )
                )
    figure3.main(
        [
            "--database",
            str(database),
            "--origin",
            "data1",
            "--calibration",
            str(calibration),
            "--bootstrap",
            "100",
            "--output",
            str(original / "figure3"),
        ]
    )
    copied = tmp_path / "copied"
    shutil.copytree(original, copied)
    original.rename(tmp_path / "disconnected")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    moved_db = copied / "inputs/stats.sqlite"
    stat = moved_db.stat()
    os.utime(moved_db, ns=(stat.st_atime_ns, stat.st_mtime_ns - 1_000_000_000))
    source = json.loads((copied / "figure3/figure3_sources.json").read_text())
    figure3.validate_source_snapshot(figure3.source_state([moved_db]), source["source_before"], base=copied / "figure3")
    common = ["--database", str(moved_db), "--origin", "data1", "--figure3-output", str(copied / "figure3")]
    tv_boundaries.main([*common, "--output", str(copied / "contours")])
    tv_facets.main([*common, "--output", str(copied / "facets")])
    tv_thresholds.main(["--contour-directory", str(copied / "contours")])
    tv_threshold_comparison.main(["--contour-directory", str(copied / "contours")])
    receipts = [
        copied / "figure3/figure3_sources.json",
        copied / "facets/facet_sources.json",
        *sorted((copied / "contours").glob("*sources.json")),
    ]
    assert len(receipts) == 5
    for path in receipts:
        receipt = json.loads(path.read_text())
        assert receipt["path_base"] == "manifest-directory"
        assert str(original) not in path.read_text()
        for field in ("source_before", "source_after", "outputs", "input_sha256", "source_code_sha256"):
            for reference in receipt.get(field, {}) if isinstance(receipt.get(field), dict) else ():
                assert not Path(reference).is_absolute() and "\\" not in reference
        for reference, identity in receipt["outputs"].items():
            output = (path.parent / reference).resolve()
            assert output.stat().st_size == identity["bytes"]
            assert figure3.sha(output) == identity["sha256"]
    with closing(sqlite3.connect(moved_db)) as connection, connection:
        connection.execute("UPDATE documents SET body=json_set(body,'$.metric_revision',5)")
    with pytest.raises(ValueError, match="databases differ"):
        figure3.validate_source_snapshot(
            figure3.source_state([moved_db]), source["source_before"], base=copied / "figure3"
        )
    with pytest.raises(ValueError, match="obsolete or missing metric protocol"):
        figure3.read_scalar_statistics([moved_db], origins=["data1"])
