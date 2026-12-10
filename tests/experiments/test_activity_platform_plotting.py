"""Activity display retains zeros, support changes and portable source identity."""

from __future__ import annotations

import json
import re
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from common.io.json import sha
from common.io.references import resolve_path
from ehk.plotting.activity import coverage, draw, limits, linear_core, validate_time_table
from experiments.paper.main_scan.activity_platform import plot, plot_plateaus
from experiments.paper.main_scan.activity_platform.design import AXIS, PS


def activity_table(*, full_design=False):
    pairs = [("diagonal", 0.005, 0.005)]
    if full_design:
        pairs = [("diagonal", a, a) for a in AXIS]
        pairs += [("antidiagonal", a, q) for a, q in zip(AXIS, reversed(AXIS))]
    rows = []
    for section, alpha, q in pairs:
        for p in PS if full_design else (0.0,):
            for policy in ("StructureM9", "OpinionM9"):
                for metric in ("R", "V"):
                    for step, value in enumerate((1.0, 0.8, 0.0, 0.0)):
                        n = 3 if step < 2 else 2
                        rows.append(
                            dict(
                                slice=section,
                                alpha=alpha,
                                q=q,
                                p=p,
                                policy=policy,
                                metric=metric,
                                step=step,
                                selected=3,
                                n=n,
                                mean=value,
                                sd=0.1,
                                low=value - 0.2,
                                high=value + 0.2,
                            )
                        )
    return pd.DataFrame(rows)


def test_zero_activity_and_shared_support_are_validated_without_adding_rescaled_metrics():
    frame = validate_time_table(activity_table())
    assert set(frame.metric) == {"R", "V"}
    assert int((frame["mean"] == 0).sum()) == 8
    summary = coverage(frame)
    assert list(summary.first_support_change) == [2, 2]
    mismatch = frame.copy()
    mismatch.loc[(mismatch.metric == "V") & (mismatch.step == 2), "n"] = 3
    with pytest.raises(ValueError, match="same observed support"):
        validate_time_table(mismatch)
    resumed = frame.copy()
    resumed.loc[resumed.step == 3, "n"] = 3
    with pytest.raises(ValueError, match="cannot increase"):
        validate_time_table(resumed)
    fractional = frame.astype({"step": float})
    fractional.loc[fractional.step == 3, "step"] = 3.1
    with pytest.raises(ValueError, match="integers"):
        validate_time_table(fractional)


@pytest.mark.parametrize("yscale", ["linear", "symlog"])
def test_draw_keeps_true_zeros_and_marks_the_first_support_loss(yscale):
    table = validate_time_table(activity_table())
    before = table.copy(deep=True)
    fig, ax = plt.subplots()
    try:
        support, count = draw(
            ax, table, "R", 3, limits(table, "R", yscale), yscale=yscale, linthresh=linear_core(table, "R")
        )
        assert count == 4 and "3->2" in support
        assert [list(line.get_ydata()) for line in ax.lines[:2]] == [[1.0, 0.8, 0.0, 0.0]] * 2
        np.testing.assert_array_equal(ax.lines[-1].get_xdata(), [2, 2])
        assert ax.get_xscale() == "symlog"
        fig.canvas.draw()
        pd.testing.assert_frame_equal(table, before)
    finally:
        plt.close(fig)


def test_rv_only_atlas_is_multipage_and_its_receipt_survives_a_copied_tree(tmp_path, monkeypatch):
    source_tree = tmp_path / "original"
    source_tree.mkdir()
    table_path = source_tree / "cell_time.csv"
    activity_table(full_design=True).to_csv(table_path, index=False)
    before = sha(table_path)
    receipt = plot.render(table_path, source_tree / "figures", atlas_only=True, metrics=("R",))
    pdf = source_tree / "figures/activity_atlas_R.pdf"
    assert len(re.findall(rb"/Type /Page\b", pdf.read_bytes())) == 2
    assert receipt["zero_mean_rows"] == 256
    assert receipt["source"] == "../cell_time.csv"
    assert receipt["source_sha256"] == before == sha(table_path)
    assert not any(":" in key or "\\" in key for key in receipt["source_code"])
    copied = tmp_path / "copied"
    shutil.copytree(source_tree, copied)
    monkeypatch.chdir(tmp_path)
    stored = json.loads((copied / "figures/time_plot_receipt.json").read_text(encoding="utf-8"))
    assert sha(resolve_path(stored["source"], base=copied / "figures")) == before
    for member, identity in stored["outputs"].items():
        assert sha(resolve_path(member, base=copied / "figures")) == identity["sha256"]


def test_parameter_slice_mismatch_is_rejected_before_rendering(tmp_path):
    frame = activity_table(full_design=True)
    frame.loc[frame["slice"] == "antidiagonal", "slice"] = "other"
    source = tmp_path / "bad.csv"
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="coverage differs"):
        plot.load(source)


def test_duration_map_preserves_exit_and_censoring_labels_and_portable_hashes(tmp_path):
    rows = []
    for section, alpha, q in [("diagonal", a, a) for a in AXIS] + [
        ("antidiagonal", a, q) for a, q in zip(AXIS, reversed(AXIS))
    ]:
        for p in PS:
            for policy, metric in plot_plateaus.PANELS:
                rows.append(
                    dict(
                        slice=section,
                        alpha=alpha,
                        q=q,
                        p=p,
                        policy=policy,
                        metric=metric,
                        burnin=4,
                        tolerance=0.1,
                        block_width=4,
                        persistence_blocks=3,
                        minimum_span=12,
                        status="quasi_plateau_right_censored" if metric == "R" else "early_transition",
                        observed_stable_span=24 if metric == "R" else 4,
                        right_censored=metric == "R",
                        isolated_outside_blocks=0,
                    )
                )
    source = tmp_path / "mean_platform_diagnostics.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    receipt = plot_plateaus.render(source, tmp_path / "figures/plateau_map", burnin=4, tolerance=0.1)
    assert receipt["counts"]["quasi_plateau"] == 128
    assert receipt["counts"]["right_censored"] == 128
    assert receipt["counts"]["early_transition"] == 128
    assert receipt["block_width"] == 4 and receipt["minimum_span"] == 12
    assert receipt["source"] == "../mean_platform_diagnostics.csv"
    svg = (tmp_path / "figures/plateau_map.svg").read_text(encoding="utf-8")
    assert "&gt;=24" in svg and "&lt;12" in svg and "4-round blocks" in svg
    for member, identity in receipt["outputs"].items():
        assert sha(resolve_path(member, base=tmp_path / "figures")) == identity["sha256"]
