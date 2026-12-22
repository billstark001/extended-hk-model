"""Fixed-window figures preserve zero, missing support and the declared grid."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from common.io.json import atomic_json, sha
from experiments.paper.main_scan.activity_platform import plot_windows
from experiments.paper.main_scan.activity_platform.design import AXIS
from experiments.paper.main_scan.activity_platform.fixed_windows import FIXED_WINDOWS


def window_source(root):
    rows = []
    for i, alpha in enumerate(AXIS[:3]):
        for start, stop in FIXED_WINDOWS:
            n = 0 if i == 1 and stop > 1 else 2
            for metric in plot_windows.ROWS:
                mean = (2.0 if metric == "h_inferred" else 0.0) if n else None
                rows.append(
                    dict(
                        slice="antidiagonal",
                        alpha=alpha,
                        q=AXIS[-i - 1],
                        p=0,
                        policy="OpinionM9",
                        start=start,
                        stop=stop,
                        metric=metric,
                        n=n,
                        selected=2,
                        mean=mean,
                        low=mean - 0.1 if n else None,
                        high=mean + 0.1 if n else None,
                    )
                )
    source = root / "cell_windows.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    atomic_json(
        root / "fixed_windows_receipt.json",
        {"schema": "ehk-activity-fixed-windows-v1", "output_sha256": {source.name: sha(source)}},
    )
    return source


def test_fixed_window_plot_breaks_lines_only_for_missing_data(tmp_path):
    frame = plot_windows.load(window_source(tmp_path))
    fig = plot_windows.window_figure(frame, "antidiagonal")
    try:
        assert len(fig.axes) == 16
        assert fig.axes[0].get_ylim()[1] >= 2.1
        assert fig.axes[8].get_ylim()[0] <= -0.1
        assert "n = 2" in fig.axes[0].get_title()
        assert len(fig.axes[8].lines) == 4
        first, later = fig.axes[8].lines[0:2]
        np.testing.assert_equal(first.get_ydata()[:3], [0, 0, 0])
        np.testing.assert_equal(later.get_ydata()[:3], [0, np.nan, 0])
    finally:
        plt.close(fig)


def test_render_authenticates_tables_and_records_portable_output_hashes(tmp_path):
    source = window_source(tmp_path)
    output = tmp_path / "figures"
    plot_windows.main(["--input", str(tmp_path), "--output", str(output)])
    receipt = json.loads((output / "window_plot_receipt.json").read_text())
    assert receipt["input_sha256"]["../cell_windows.csv"] == sha(source)
    assert set(receipt["outputs"]) == {"activity_windows_antidiagonal.pdf", "activity_windows_antidiagonal.png"}
    for name, product in receipt["outputs"].items():
        assert sha(output / name) == product["sha256"]
    with pytest.raises(ValueError, match="nonempty"):
        plot_windows.render(tmp_path, output)
    with pytest.raises(ValueError, match="overlaps"):
        plot_windows.render(tmp_path, tmp_path, overwrite=True)
    source.write_text("changed")
    with pytest.raises(ValueError, match="authenticate"):
        plot_windows.render(tmp_path, output, overwrite=True)
