"""Exact analytical examples and rendering without a manuscript checkout."""

import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from experiments.paper_theory.illustrations.finite_exposure import enumerate_step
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
    for name in ("theory_k_j_illustration_20261109", "rewiring_eligibility", "rewiring_eligibility_2to3"):
        for suffix in (".pdf", ".png"):
            assert (tmp_path / (name + suffix)).stat().st_size > 1000
