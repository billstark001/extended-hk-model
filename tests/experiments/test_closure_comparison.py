"""Closure figures and tables share recorded history/algorithm groups."""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from common.io.latex import write_tabular
from ehk.analysis.records import ScenarioStatistics
from experiments.paper.mechanisms.network_structure import closure_comparison as closure


@pytest.mark.parametrize("x,y,a,b,expected", [
    ([0, 1, 3], [0, 2, -2], .5, 2, 1.75),
    ([0, 1, 3], [0, 2, -2], 2, .5, 1.75),
    ([0, 1, 3], [0, 2, -2], -1, 4, .5),
    ([-1, 0, 2], [-2, 0, 2], -.5, 1, .25),
    ([0, 1, 3], [0, 2, -2], 2, 2, 0),
])
def test_clipped_piecewise_integral_preserves_nonuniform_and_signed_segments(x, y, a, b, expected):
    assert closure.piecewise_linear_integral_trapz(np.array(x), np.array(y), a, b) == pytest.approx(expected)


def _row(history, algorithm="Random", value=1.0, step=100):
    return ScenarioStatistics(
        name="s_rep_example", recsys_type=algorithm, post_retain_count=history, step=step,
        pathway_integral=value, last_community_count=2 * value,
        last_opinion_peak_count=3 * value, triads=100 * value,
    )


def test_summary_preserves_history_and_algorithm_and_uses_population_sd():
    rows = [_row(3, value=10), _row(0, value=1), _row(0, value=3, step=20_000),
            _row(3, "StructureM9", value=20), _row(3, value=14, step=20_000)]
    groups = closure.summarize_statistics(rows)
    assert [(group.history, group.algorithm, group.n) for group in groups] == [
        (0, "Random", 2), (3, "Random", 2), (3, "StructureM9", 1),
    ]
    assert groups[0].means == pytest.approx((2, 4, 6, 200))
    assert groups[0].stds == pytest.approx((1, 2, 3, 100))
    assert groups[1].means == pytest.approx((12, 24, 36, 1200))
    assert groups[1].stds == pytest.approx((2, 4, 6, 200))
    assert [group.at_limit for group in groups] == [1, 1, 0]


def test_tabular_precision_escaping_and_unavailable_fields(tmp_path):
    algorithm = "Random_10% & {x} \\score #$^~"
    rows = [_row(None, algorithm, 1, None), _row(None, algorithm, 3, 20_000),
            replace(_row(0, None), triads=None)]
    groups = closure.summarize_statistics(rows)
    path = write_tabular(tmp_path / "tables" / "closure_comparison.tex",
                         headers=closure.TABLE_HEADERS, rows=closure.table_rows(groups), alignment="llrrrrr")
    table = path.read_text()
    assert table.startswith("\\begin{tabular}{llrrrrr}\n\\toprule\n")
    assert table.endswith("\\bottomrule\n\\end{tabular}\n")
    assert "\\caption" not in table and "\\label" not in table
    assert r"-- & Random\_10\% \& \{x\} \textbackslash{}score \#\$\textasciicircum{}\textasciitilde{}" in table
    assert r"$2.00000 \pm 1.00000$ & $4.00 \pm 2.00$ & $6.00 \pm 3.00$ & $200.00 \pm 100.00$ & -- \\" in table
    assert r"0 & -- & $1.00000 \pm 0.00000$ & $2.00 \pm 0.00$ & $3.00 \pm 0.00$ & -- & 0 \\" in table
    assert groups[-1].history is None and groups[-1].at_limit is None


def test_table_only_uses_the_original_selected_cohort_without_rendering(tmp_path, monkeypatch):
    calls = []

    def read(database, **options):
        calls.append((database, options))
        return [_row(3, value=1), _row(0, value=5),
                replace(_row(0, value=99), name="s_grad_unrelated")]

    monkeypatch.setattr(closure, "read_statistics", read)
    monkeypatch.setattr(closure, "_plot_summary", lambda *args: pytest.fail("table-only rendered a figure"))
    database = tmp_path / "selected.sqlite"
    closure.main(["--database", str(database), "--origin", "chosen", "--analysis-id", "revision",
                  "--output", str(tmp_path), "--table-only"])
    assert calls == [([database], dict(mode="replicate", origins=["chosen"], analysis_id=["revision"]))]
    table = (tmp_path / "tables/closure_comparison.tex").read_text()
    assert "$1.00000" in table and "$5.00000" in table and "99.00000" not in table
    assert not (tmp_path / "figures").exists()


def test_default_multi_history_cli_renders_separately_and_exports_the_same_groups(tmp_path, monkeypatch):
    monkeypatch.setattr(closure, "read_statistics", lambda *args, **kwargs: [
        _row(3, value=10), _row(0, value=1), _row(0, value=3), _row(None, value=30),
    ])
    saved = []

    def save(figure, path):
        try:
            saved.append((Path(path).name, figure.axes[0].patches[0].get_height()))
            figure.canvas.draw()
        finally:
            plt.close(figure)

    monkeypatch.setattr(closure, "plt_save_and_close", save)
    closure.main(["--output", str(tmp_path)])
    assert saved == [("replicate_zignani_kh0", 2), ("replicate_zignani_kh3", 10),
                     ("replicate_zignani_khunavailable", 30)]
    table = (tmp_path / "tables/closure_comparison.tex").read_text()
    assert "$2.00000" in table and "$10.00000" in table and "$30.00000" in table
