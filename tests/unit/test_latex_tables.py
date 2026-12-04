"""Scientific table exports preserve precision and reject incomplete publication files."""

import math

import numpy as np
import pytest

from common.io import latex


def test_numeric_formats_preserve_si_and_mean_sd_conventions():
    assert latex.fixed(.53226, 5) == ".53226"
    assert latex.fixed(-.03204, 5) == "-.03204"
    assert latex.fixed(.5, 2, leading_zero=True) == "0.50"
    assert latex.fixed(16869.27, 2, thousands=True) == "16,869.27"
    assert latex.integer(np.int64(8476), thousands=True) == "8,476"
    assert latex.integer(32.) == "32"
    assert latex.mean_sd(.53226, .12345, 5) == r"$0.53226 \pm 0.12345$"
    assert isinstance(latex.mean_sd(1, 0, 2), latex.RawLatex)
    assert latex.count_share(8476, 12285) == "8,476 (68.99%)"
    assert latex.count_share(0, 1) == "0 (0.00%)"


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, True, "1"])
def test_numeric_formats_reject_invalid_values(value):
    with pytest.raises(ValueError):
        latex.fixed(value, 2)
    with pytest.raises(ValueError):
        latex.integer(value)


@pytest.mark.parametrize("value", [1.5, -.5])
def test_integer_does_not_round_counts(value):
    with pytest.raises(ValueError, match="integer"):
        latex.integer(value)


@pytest.mark.parametrize("precision", [-1, 1.5, True])
def test_fixed_precision_is_an_explicit_nonnegative_integer(precision):
    with pytest.raises(ValueError, match="Precision"):
        latex.fixed(.5, precision)


def test_sd_and_share_constraints_do_not_silently_repair_values():
    with pytest.raises(ValueError, match="Standard deviation"):
        latex.mean_sd(1, -1, 2)
    for count, total in [(1, 0), (-1, 2), (3, 2), (1.5, 2), (1, math.nan)]:
        with pytest.raises(ValueError):
            latex.count_share(count, total)


def test_booktabs_is_bare_and_escapes_text_but_preserves_explicit_markup(tmp_path):
    path = latex.write_tabular(
        tmp_path / "tables" / "values.tex",
        headers=[latex.RawLatex(r"$k_h$"), "Algorithm", latex.RawLatex(r"\shortstack{Count\\share}")],
        rows=[[0, "Random_10% & {x} \\score #$^~\nnext", latex.count_share(8476, 12285)],
              [3, "StructureM9", latex.mean_sd(.5, .1, 2)]],
        alignment="llr",
    )
    result = path.read_text()
    assert result.startswith("\\begin{tabular}{llr}\n\\toprule\n")
    assert result.endswith("\\bottomrule\n\\end{tabular}\n")
    assert r"$k_h$ & Algorithm & \shortstack{Count\\share} \\" in result
    assert r"Random\_10\% \& \{x\} \textbackslash{}score \#\$\textasciicircum{}\textasciitilde{} next" in result
    assert r"8,476 (68.99\%)" in result
    assert r"$0.50 \pm 0.10$" in result
    assert "\\caption" not in result and "\\label" not in result and "\\begin{table}" not in result


def test_bad_width_and_nonfinite_cells_leave_existing_table_unchanged(tmp_path):
    path = tmp_path / "values.tex"
    path.write_text("previous table")
    for headers, rows, alignment in [
        (["a"], [[1, 2]], "r"), (["a"], [[1]], "rr"), (["a"], [[1]], "|r|"),
        (["a"], [[math.nan]], "r"), ([], [], ""),
    ]:
        with pytest.raises(ValueError):
            latex.write_tabular(path, headers=headers, rows=rows, alignment=alignment)
        assert path.read_text() == "previous table"


def test_failed_atomic_write_retains_previous_table_and_removes_temporary(tmp_path, monkeypatch):
    path = tmp_path / "values.tex"
    path.write_text("previous table")
    original = type(path).write_text

    def interrupted_write(temporary, text, **kwargs):
        original(temporary, "partial", **kwargs)
        raise OSError("interrupted")

    monkeypatch.setattr(type(path), "write_text", interrupted_write)
    with pytest.raises(OSError, match="interrupted"):
        latex.write_tabular(path, headers=["a"], rows=[[1]], alignment="r")
    assert path.read_text() == "previous table"
    assert list(tmp_path.iterdir()) == [path]
