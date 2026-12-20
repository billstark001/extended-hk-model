"""Finite grid matrices, conditional bars and manuscript table exports."""

from itertools import product

import pytest

from common.io.json import sha
from experiments.paper_theory.evidence import grid_audit_figures


def _rows(*, single=False):
    rows = []
    for eps, state, b in product((0.2, 0.4, 0.8), range(4), (81, 161, 241, 321)):
        if single and (eps, state) != (0.2, 0):
            continue
        row = dict(
            epsilon=eps,
            initial=state,
            bins=b,
            processes=1 if single else 16,
            reference_bins=241,
            comparison_bins=81,
            population=500,
            ratio=10,
            tau=30,
            alpha=0.02,
            quadrature=33,
            bootstrap_samples=1000,
            bootstrap_seed=42,
            confidence_level=0.95,
            dynamics="hk",
            recommender="random",
            opinion_method="measure_moving",
            initial_hash=f"start-{state}",
            process_seeds="1" if single else ",".join(map(str, range(16))),
            micro_relaxation_node=2.1,
            micro_relaxation_edge=None,
            relaxation_node=-0.03,
            relaxation_edge=None,
        )
        scale = (1 + state * 0.42) * (1 + (81 / b) ** (state + 1))
        values = {
            "w1": (0.00015 if eps == 0.8 else 0.032) * scale,
            "d_node": 0.005 * scale,
            "d_edge": eps * 0.03 * scale,
        }
        if (eps, state, b) == (0.8, 3, 321):
            values["w1"] = 0.0000092
        for key, value in values.items():
            row[key] = value
            row[key + "_lower"] = None if single else value * 0.8
            row[key + "_upper"] = None if single else value * 1.3
        rows.append(row)
    return rows


def test_conditional_panels_and_pure_tabular_files(tmp_path):
    rows = _rows()
    # A conditional percentile interval may lie entirely above the point.
    rows[0].update(w1_lower=0.07, w1_upper=0.08)
    result = grid_audit_figures.render(reversed(rows), tmp_path)
    expected = {"grid_audit." + ext for ext in ("png", "pdf", "txt", "tex")} | {
        "grid_energy.tex",
        "grid_relaxation.tex",
    }
    assert result["files"] == {name: sha(tmp_path / name) for name in expected}
    assert result["renderer_sha256"] == sha(grid_audit_figures.__file__)
    assert result["layout"]["epsilons"] == [0.2, 0.4, 0.8]
    assert result["layout"]["bins"] == [81, 161, 241, 321]
    assert result["layout"]["scales"] == {"w1": "log", "d_node": "linear", "d_edge": "linear"}
    assert "95%" in result["caption"] and "1000" in result["caption"]
    assert (tmp_path / "grid_audit.txt").read_text().strip() == result["caption"]
    for kind, count in (("audit", 12), ("energy", 24), ("relaxation", 24)):
        body = (tmp_path / f"grid_{kind}.tex").read_text()
        assert body.startswith(r"\begin{tabular}") and body.rstrip().endswith(r"\end{tabular}")
        assert body.count(r"\\") == 1 + count
        assert "$B=81$ & $B=161$ & $B=241$ & $B=321$" in body
    assert r"$9.2\times10^{-6}$" in (tmp_path / "grid_audit.tex").read_text()
    assert r"0.2 & 0 & $\rho$ & $1$ & " in (tmp_path / "grid_energy.tex").read_text()
    relaxation = (tmp_path / "grid_relaxation.tex").read_text()
    assert r"$\rho$ & $2.1$ & $-0.03$" in relaxation
    assert r"$E$ & -- & --" in relaxation


def test_near_zero_bootstrap_bound_does_not_set_the_scale(tmp_path):
    rows = _rows()
    rows[0]["w1_lower"] = 3e-18
    rows[1]["w1_lower"] = 0
    result = grid_audit_figures.render(rows, tmp_path)
    assert result["layout"]["scales"]["w1"] == "symlog"
    assert result["layout"]["linear_thresholds"]["w1"] == pytest.approx(1e-5, abs=0)
    assert "linear through" in result["caption"]


def test_one_state_one_process_with_no_intervals(tmp_path):
    rows = _rows(single=True)
    rows[0]["w1"] = 0.0
    for row in rows:
        row["d_node"] = None
    result = grid_audit_figures.render(rows, tmp_path)
    assert "bootstrap" not in result["caption"]
    assert "offsets" not in result["caption"]
    assert result["layout"]["initials"] == [0]
    assert r"$\rho$ & -- & --" in (tmp_path / "grid_energy.tex").read_text()


@pytest.mark.parametrize("fault", ["incomplete", "duplicate", "identity", "bounds", "nan", "cohort", "clock", "mixed"])
def test_invalid_matrix_produces_no_artifacts(tmp_path, fault):
    rows = _rows()
    if fault == "incomplete":
        rows.pop()
    elif fault == "duplicate":
        rows.append(rows[0])
    elif fault == "identity":
        rows[0]["initial_hash"] = "changed"
    elif fault == "bounds":
        rows[-1]["w1_lower"] = 1.2
    elif fault == "nan":
        rows[1]["w1"] = float("nan")
    elif fault == "cohort":
        rows[0]["process_seeds"] = "9"
    elif fault == "clock":
        rows[0]["micro_relaxation_node"] = 10
    elif fault == "mixed":
        rows[0]["tau"] = 50
    with pytest.raises(ValueError):
        grid_audit_figures.render(rows, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("single", [True, False])
def test_w1_intervals_require_replicated_processes(tmp_path, single):
    rows = _rows(single=single)
    if single:
        rows[0].update(w1_lower=0.01, w1_upper=0.09)
    else:
        rows[0].update(w1_lower=None, w1_upper=None)
    with pytest.raises(ValueError, match="interval for w1"):
        grid_audit_figures.render(rows, tmp_path)
