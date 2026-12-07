"""The single five-panel history figure preserves authenticated six-block CIs.

All tables and figures here are synthetic temporary test fixtures, not model
observations or replacement manuscript evidence.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.io.json import atomic_json, sha

POLICIES = ("StructureM9", "OpinionM9")
HISTORIES = (0, 2, 6)
POSTS = (0.0, 0.1, 0.25, 0.5)
METRICS = ("rewiring_events", "normalized_rewiring_time", "closed_triads")
ABSOLUTE = "mean_rewire_step"
ATTAINMENT = "first_attainment_is_0p8"
STEM = "history_reposting"


def _six_block_row(policy, history, p, metric, blocks):
    values = np.asarray(blocks, dtype=np.float64)
    assert len(values) == 6
    mean = float(values.mean())
    width = 2.570581835636314 * float(values.std(ddof=1)) / np.sqrt(6)
    result = dict(
        policy=policy,
        kh=history,
        p=p,
        metric=metric,
        n_runs=72,
        n_blocks=6,
        mean=mean,
        population_std=float(np.repeat(values, 12).std(ddof=0)),
        ci95_low=mean - width,
        ci95_high=mean + width,
    )
    if metric == ATTAINMENT:
        result.update(n_eligible=72, n_reached=72, n_unreached=0, n_excluded=0)
    return result


def _signed_tables(directory, *, absolute_crosses_zero=False):
    directory.mkdir(parents=True)
    means, additional = [], []
    noise = np.array([-2.0, -1.0, 0.0, 0.0, 1.0, 2.0])
    for policy in POLICIES:
        offset = int(policy == "OpinionM9")
        for history in HISTORIES:
            for p in POSTS:
                bases = dict(
                    rewiring_events=3500 + 200 * offset + 100 * history + 500 * p,
                    normalized_rewiring_time=0.08 + 0.01 * offset + history / 300 + p / 4,
                    closed_triads=18000 + 2000 * offset + 500 * history + 8000 * p,
                )
                for metric in METRICS:
                    scale = {
                        "rewiring_events": 20.0,
                        "normalized_rewiring_time": 0.005,
                        "closed_triads": 100.0,
                    }[metric]
                    blocks = bases[metric] + scale * noise
                    if metric == "normalized_rewiring_time" and policy == POLICIES[0] and history == 0 and p == 0:
                        # Nonnegative observations can have an unadjusted t CI below zero.
                        blocks = np.array([0.001, 0.002, 0.003, 0.004, 0.005, 1.0])
                    means.append(_six_block_row(policy, history, p, metric, blocks))
                if absolute_crosses_zero:
                    blocks = np.array([1.0, 2.0, 3.0, 5.0, 7.0, 900.0]) + 7 * history + 100 * p + 10 * offset
                else:
                    blocks = 50 + 7 * history + 100 * p + 10 * offset + noise
                additional.append(_six_block_row(policy, history, p, ABSOLUTE, blocks))
                additional.append(_six_block_row(policy, history, p, ATTAINMENT,
                                                 500 + 100*history + 1000*p + 50*offset + 10*noise))
    frames = {"means.csv": pd.DataFrame(means), "means_additional.csv": pd.DataFrame(additional)}
    for name, frame in frames.items():
        frame.to_csv(directory / name, index=False)
    _resign(directory)
    return frames


def _resign(directory):
    atomic_json(
        directory / "analysis_receipt.json",
        dict(
            schema=3,
            completed_runs=1728,
            independent_blocks=6,
            attainment={"metric": ATTAINMENT},
            selection={"purpose": "synthetic renderer contract test only"},
            files={name: sha(directory / name) for name in ("means.csv", "means_additional.csv")},
        ),
    )


def _render(source, output):
    import matplotlib

    matplotlib.use("Agg", force=True)
    from experiments.paper.reposting.history import figure

    return figure.plot(source, output)


def test_single_raw_figure_has_equal_p_positions_correct_cis_and_five_panels(tmp_path):
    source, output = tmp_path / "analysis", tmp_path / "publication"
    tables = _signed_tables(source)
    receipt = _render(source, output)
    assert receipt["schema"] == 2 and receipt["selected"] == "raw_means"
    assert "candidates" not in receipt and "default_candidate" not in receipt
    layout = receipt["figure"]
    assert layout["grid"] == [2, 3] and layout["metric_panels"] == 5 and layout["legend_cell"] == [1, 2]
    panels = {panel["metric"]: panel for panel in layout["panels"]}
    expected_positions = dict(zip((*METRICS[:2], ABSOLUTE, ATTAINMENT, METRICS[2]),
                                  ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1))))
    assert set(panels) == set(expected_positions)
    for metric, position in expected_positions.items():
        panel = panels[metric]
        assert (panel["row"], panel["column"]) == position
        assert bool(panel["xlabel"]) is (position[0] == 1)
        np.testing.assert_array_equal(panel["xticks"], [0, 1, 2, 3])
        assert [float(label.replace("$", "")) for label in panel["xticklabels"]] == list(POSTS)
        assert len(panel["lines"]) == 6
        frame = tables["means_additional.csv"] if metric in (ABSOLUTE, ATTAINMENT) else tables["means.csv"]
        for line in panel["lines"]:
            assert line["p"] == list(POSTS)
            np.testing.assert_array_equal(line["base_x"], [0, 1, 2, 3])
            np.testing.assert_allclose(np.diff(line["x"]), 1.0, atol=1e-14)
            selected = frame[
                (frame.metric == metric) & (frame.policy == line["policy"]) & (frame.kh == line["kh"])
            ].sort_values("p")
            for field in ("mean", "ci95_low", "ci95_high"):
                np.testing.assert_allclose(line[field], selected[field], rtol=1e-12, atol=1e-12)
    absolute = panels[ABSOLUTE]
    assert absolute["yscale"] == "log"
    assert absolute["raw_ylim"][0] > 0
    normalized = panels["normalized_rewiring_time"]
    original_low = float(tables["means.csv"].loc[lambda f: f.metric == "normalized_rewiring_time", "ci95_low"].min())
    assert original_low < 0 and normalized["raw_ylim"][0] <= original_low
    assert {path.name for path in output.rglob("*.pdf")} == {STEM + ".pdf"}
    assert {path.name for path in output.rglob("*.png")} == {STEM + ".png"}
    assert not (output / "candidates").exists()
    for value in receipt["selected_files"].values():
        assert sha(output / value["path"]) == value["sha256"]


def test_absolute_time_symlog_preserves_negative_ci_without_clipping(tmp_path):
    source, output = tmp_path / "analysis", tmp_path / "publication"
    tables = _signed_tables(source, absolute_crosses_zero=True)
    receipt = _render(source, output)
    panel = next(p for p in receipt["figure"]["panels"] if p["metric"] == ABSOLUTE)
    assert panel["yscale"] == "symlog"
    assert panel["scale_decision"]["linthresh"] > 0
    lower = float(tables["means_additional.csv"].ci95_low.min())
    upper = float(tables["means_additional.csv"].ci95_high.max())
    assert lower < 0 and panel["raw_ylim"][0] <= lower and panel["raw_ylim"][1] >= upper
    assert any(value < 0 for line in panel["lines"] for value in line["display_ci95_low"])


@pytest.mark.parametrize("corruption", ("unsigned_edit", "duplicate_condition"))
def test_additional_absolute_metric_is_authenticated_and_has_unique_conditions(tmp_path, corruption):
    source, output = tmp_path / "analysis", tmp_path / "publication"
    tables = _signed_tables(source)
    additional = tables["means_additional.csv"].copy()
    if corruption == "unsigned_edit":
        additional.loc[0, "mean"] += 1
    else:
        additional.iloc[1] = additional.iloc[0]
    additional.to_csv(source / "means_additional.csv", index=False)
    if corruption == "duplicate_condition":
        _resign(source)
    with pytest.raises(ValueError):
        _render(source, output)
    assert not (output / "plot_receipt.json").exists()


def test_renderer_needs_only_two_mean_tables_not_raw_contrasts_or_estimator(tmp_path):
    source, output = tmp_path / "analysis", tmp_path / "publication"
    _signed_tables(source)
    # No contrast, SQLite, original history or simulator source is supplied.
    script = r"""
import importlib.abc
import sys
class NoComputationOrRaw(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = ('smp_bindings', 'smp_meso_bindings', 'ehk.micro.history',
            'experiments.paper.reposting.history.analysis', 'experiments.paper.reposting.history.store',
            'experiments.paper.reposting.history.study', 'experiments.paper.reposting.history.legacy')
        if fullname.startswith(blocked):
            raise AssertionError('standalone renderer imported raw/estimation code: '+fullname)
sys.meta_path.insert(0, NoComputationOrRaw())
from experiments.paper.reposting.history.figure import plot
receipt=plot(sys.argv[1],sys.argv[2])
assert receipt['selected']=='raw_means' and receipt['figure']['metric_panels']==5
print('rendered from authenticated means only')
"""
    root = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "MPLBACKEND": "Agg", "PYTHONPATH": os.pathsep.join((str(root), str(root / "src")))}
    completed = subprocess.run(
        [sys.executable, "-c", script, str(source), str(output)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "means only" in completed.stdout


@pytest.mark.parametrize("retired", (("--layout", "pairedheatmap"), ("--no-candidates",), ("--style", "groupedbar")))
def test_cli_exposes_no_retired_layout_or_candidate_switches(tmp_path, retired):
    from experiments.paper.reposting.history import __main__ as cli

    with pytest.raises(SystemExit) as error:
        cli.main(["plot", "--analysis", str(tmp_path / "input"), "--output", str(tmp_path / "output"), *retired])
    assert error.value.code == 2


def test_plot_api_contains_no_alternative_design_parameters():
    from experiments.paper.reposting.history import figure

    assert list(inspect.signature(figure.plot).parameters) == ["tables", "output"]
    assert not hasattr(figure, "_heatmap") and not hasattr(figure, "_groupedbar")
    assert not hasattr(figure, "select_candidate")


def test_first_attainment_panel_rejects_retired_auc_exports_before_drawing(tmp_path):
    from experiments.paper.reposting.history.figure import _read_tables

    source = tmp_path / "old-analysis"
    source.mkdir()
    atomic_json(source / "analysis_receipt.json", {"schema": 2})
    with pytest.raises(ValueError, match="Retired AUC.*rerun history analyze"):
        _read_tables(source)


def test_first_attainment_table_requires_six_populated_blocks_without_drawing(tmp_path):
    from experiments.paper.reposting.history import figure

    tables = _signed_tables(tmp_path / "analysis")
    first = tables["means_additional.csv"].copy()
    first.loc[first.metric == ATTAINMENT, "n_blocks"] = 5
    with pytest.raises(ValueError, match="six populated.*attainment_seed_blocks"):
        figure._validate_means(first, figure.ADDITIONAL_METRICS, "synthetic first-attainment table")


def test_first_attainment_panel_has_raw_clock_and_no_retired_auc_branch():
    from experiments.paper.reposting.history import figure

    assert figure.METRICS[3] == ATTAINMENT
    assert ATTAINMENT in figure.RAW_LABELS
    assert "subjective_index_auc" not in figure.METRICS
    assert "subjective_index_auc" not in figure.RAW_LABELS
    assert figure.RAW_DIVISORS[ATTAINMENT] == 1
    caption = figure._caption("log", "symlog")
    assert "I_s=0.8" in caption and "terminal multiple-peak" in caption
    assert "linearly interpolated" in caption and "Unreached" in caption


def test_first_attainment_tables_load_authenticated_counts_without_drawing(tmp_path):
    from experiments.paper.reposting.history import figure

    tables = _signed_tables(tmp_path / "analysis")
    frames, identities, receipt = figure._read_tables(tmp_path / "analysis")
    assert len(frames["means.csv"]) == 72
    assert len(frames["means_additional.csv"]) == 48
    assert set(frames["means_additional.csv"].metric) == {ABSOLUTE, ATTAINMENT}
    assert set(frames["means.csv"].metric) == set(METRICS)
    assert receipt["schema"] == 3 and len(identities) == 3
    for name, frame in frames.items():
        pd.testing.assert_frame_equal(frame, tables[name], check_dtype=False)
