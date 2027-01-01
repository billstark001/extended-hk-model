"""Exact analytical examples and rendering without a manuscript checkout."""

import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.paper_theory.illustrations.finite_exposure import enumerate_step
from experiments.paper_theory.illustrations.rewiring_eligibility import coefficients, list_lengths
from theory.exposure import concordant_counts


def test_exact_list_example_preserves_mass_and_mean():
    counts, hk, deffuant, rewiring = enumerate_step()
    assert sum(counts.values()) == sum(hk.values()) == sum(deffuant.values()) == 1
    assert sum(rewiring.values()) == 0
    assert sum(x * p for x, p in hk.items()) == sum(x * p for x, p in deffuant.items())
    law = concordant_counts(0.5, 0.5, 2, 2)
    for (u, v), probability in counts.items():
        assert probability == Fraction(float(law[u, v])).limit_denominator()
    assert hk != deffuant


def test_list_lengths_use_equal_colors_and_swapped_allocations():
    fig = list_lengths()
    try:
        assert len(fig.axes) == 4 and len(fig.legends) == 2
        assert [ax.get_yscale() for ax in fig.axes] == ["linear", "linear", "log", "linear"]
        for ax in fig.axes:
            assert ax.get_xscale() == "log" and len(ax.lines) == 8
            assert len({line.get_color() for line in ax.lines}) == 4
        for i, (k, j) in enumerate(((6, 4), (15, 10), (30, 20), (60, 40))):
            for ax in fig.axes:
                first, second = ax.lines[2 * i : 2 * i + 2]
                assert first.get_color() == second.get_color()
                assert not first.is_dashed() and second.is_dashed()
            for index, (n, r) in enumerate(((k, j), (j, k)), start=2 * i):
                x = fig.axes[0].lines[index].get_xdata()
                h = (1 - (1 - x) ** n) * (1 - 0.7**r)
                for ax, expected in zip(fig.axes, (1 - (1 - x) ** r, h, h / n, h / (n * x)), strict=True):
                    np.testing.assert_allclose(ax.lines[index].get_ydata(), expected, atol=1e-14)
    finally:
        plt.close(fig)


def test_reversing_baseline_lengths_changes_per_edge_order():
    grid = np.array([0.1, 0.3, 1.0])
    _, h, rate, _ = coefficients(grid, 15, 10)
    _, swapped, swapped_rate, _ = coefficients(grid, 10, 15)
    assert h[0] > swapped[0] and rate[0] < swapped_rate[0]
    assert np.isclose(h[1], swapped[1]) and rate[1] < swapped_rate[1]


def test_illustration_cli_needs_no_manuscript_or_runtime(tmp_path):
    root = Path(__file__).resolve().parents[2]
    script = """
import builtins, os, runpy, sys
original_import = builtins.__import__
def guard_import(name, *args, **kwargs):
    if name.startswith(("paper_api", "smp_bindings", "smp_meso_bindings")):
        raise AssertionError("illustration imported runtime or manuscript: " + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guard_import
def guard(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes, os.PathLike)):
        if "extended-hk-model-paper" in os.fsdecode(args[0]).replace("\\\\", "/").lower():
            raise AssertionError("manuscript access: " + str(args[0]))
sys.addaudithook(guard)
sys.argv = ["experiments.paper_theory", "illustrate", "--output-dir", sys.argv[1]]
runpy.run_module("experiments.paper_theory", run_name="__main__")
"""
    subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path)], cwd=root, check=True)
    assert {path.stem for path in tmp_path.glob("*.pdf")} == {"finite_exposure", "list_lengths"}
    for name in ("finite_exposure", "list_lengths"):
        for suffix in (".pdf", ".png"):
            assert (tmp_path / (name + suffix)).stat().st_size > 1000
