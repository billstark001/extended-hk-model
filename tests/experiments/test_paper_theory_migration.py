"""Regression checks for reading frozen data and the relocated runtime boundary."""

import ast
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from theory.runtime.kinetic import KineticParameters, KineticResolution, kinetic_request


def test_source_packages_follow_repository_dependency_direction():
    root = Path(__file__).resolve().parents[2]
    for package in ("common", "ehk", "theory"):
        forbidden = {"experiments"} | ({"ehk", "theory"} if package == "common" else set())
        for path in (root / "src" / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = (
                    [alias.name for alias in node.names]
                    if isinstance(node, ast.Import)
                    else [node.module]
                    if isinstance(node, ast.ImportFrom) and not node.level
                    else []
                )
                assert not any(name and name.split(".")[0] in forbidden for name in names), path


def test_imports_need_no_runtime_or_data_and_create_no_outputs(tmp_path):
    output = tmp_path / "absent"
    code = f"""
import os, builtins, importlib, pathlib
os.environ["EHK_PAPER_THEORY_OUTPUT_DIR"] = {str(output)!r}
original_import = builtins.__import__
def guard(name, *args, **kwargs):
    if name.startswith(("smp_bindings", "smp_meso_bindings")):
        raise AssertionError("runtime imported while only loading analysis code")
    return original_import(name, *args, **kwargs)
builtins.__import__ = guard
for path in pathlib.Path("experiments/paper_theory").rglob("*.py"):
    if path.name != "__main__.py":
        importlib.import_module(".".join(path.with_suffix("").parts))
assert not pathlib.Path({str(output)!r}).exists()
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parents[2])


def test_rewiring_only_probe_preserves_zero_influence_and_uniform_law():
    p = KineticParameters(influence=0.0, rewiring=0.5, steps=1)
    request = kinetic_request(
        "split",
        p,
        KineticResolution(),
        record_steps=(0, 1),
        snapshot_fields=("rho", "edge"),
        observable_fields=("node_energy", "edge_energy"),
    )
    assert request["dynamics"]["influence"] == 0.0
    assert request["dynamics"]["rewiring_rate"] == 0.5
    assert request["initial"] == {"type": "uniform", "opinion_min": -1.0, "opinion_max": 1.0, "probabilities": []}
    assert request["snapshots"]["record_steps"] == [0, 1]
    assert request["snapshots"]["rho"] and request["snapshots"]["edge"]
    assert request["stopping"]["mode"] == "fixed_steps"


def test_scan_resolution_follows_selected_observations():
    p = KineticParameters()
    key = "distance_kde_subdivisions"
    empty = kinetic_request("empty", p, KineticResolution(), record_steps=(1, 3))
    assert key not in empty["resolution"]
    assert empty["snapshots"]["record_steps"] == []
    for n in (0, 8, 16):
        res = KineticResolution(distance_grid_size=257, distance_kde_subdivisions=n)
        request = kinetic_request("density", p, res, observable_fields=("polarization",))
        assert request["resolution"][key] == n
        assert request["resolution"]["distance_grid_size"] == 257
    for invalid in (None, False, 1.5, -1):
        with pytest.raises(ValueError, match=key):
            kinetic_request("bad", p, KineticResolution(distance_kde_subdivisions=invalid), observable_fields=("pathway",))


def test_pathway_endpoint_choice_is_independent_of_observable_selection():
    from theory.parameters import Parameters
    from theory.runtime.measure import measure_request

    for choice in (True, False):
        request = measure_request("measure", Parameters(), endpoint_complement=choice)
        assert request["observables"]["endpoint_complement"] is choice
        request = kinetic_request(
            "pathway", KineticParameters(), KineticResolution(),
            observable_fields=("pathway",), endpoint_complement=choice,
        )
        assert request["observables"]["pathway"] is True
        assert request["observables"]["endpoint_complement"] is choice
        assert request["observables"]["polarization"] is False
    request = kinetic_request("default", KineticParameters(), KineticResolution(), observable_fields=("pathway",))
    assert request["observables"]["endpoint_complement"] is True


@pytest.mark.parametrize("version", [
    "moving_moment_v1", "moving_moment_hull_v1", "moving_linear_hull_v1", "moving_moment_source_v1",
])
def test_scan_adapter_selects_moving_representation_and_required_confidence(version):
    p = KineticParameters(opinion_method="measure_moving", moving_representation_version=version)
    request = kinetic_request("moving-scan", p, KineticResolution())
    assert request["confidence_mode"] == "actual_support"
    assert request["moving"] == {
        "representation_version": version, "supports_per_bin": 2,
        "hk_closure": "finite_count_gaussian", "structure_mode": "histogram_l0",
    }
    assert request == kinetic_request("moving-scan", replace(p, confidence_mode="actual_support"), KineticResolution())
    with pytest.raises(ValueError, match="requires actual_support"):
        kinetic_request("wrong-support", replace(p, confidence_mode="cell_average"), KineticResolution())
    fixed = kinetic_request("fixed", KineticParameters(), KineticResolution())
    assert fixed["confidence_mode"] == "cell_average" and "moving" not in fixed


@pytest.mark.parametrize("changes", [
    {"moving_representation_version": "unknown"}, {"moving_supports_per_bin": 3},
    {"moving_hk_closure": "bounded_gaussian"}, {"moving_structure_mode": "native_overlap"},
])
def test_scan_adapter_rejects_unsupported_moving_approximations(changes):
    with pytest.raises(ValueError, match="unsupported moving"):
        kinetic_request("unsupported", KineticParameters(opinion_method="measure_moving", **changes), KineticResolution())
