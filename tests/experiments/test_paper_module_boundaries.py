"""Keep study ownership separate from reusable EHK libraries after relocation."""

import ast
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("package", ("analysis", "micro", "metrics", "bridges", "plotting"))
def test_ehk_libraries_do_not_import_experiment_implementations(package):
    violations = []
    for path in (ROOT / "src" / "ehk" / package).rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            names = ([node.module or ""] if isinstance(node, ast.ImportFrom)
                     else [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
            if any(name == "experiments" or name.startswith("experiments.") for name in names):
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not violations, "Study implementation imported by a library: " + ", ".join(violations)


def test_retired_python_packages_have_no_forwarders():
    retired = (
        "analysis", "bridge_dynamics", "epsilon_scan", "kde_approximation", "mechanism_cases",
        "metric_comparison", "pathway_controls", "pathway_index", "pathway_metrics",
        "recommendation", "recommendation_shared", "recommender_variants", "replicate",
    )
    root = ROOT / "experiments" / "paper"
    assert not [str(root / name) for name in retired if (root / name).exists()]
    assert not (root / "scenarios.py").exists()
    assert not (root / "study.py").exists()
    assert not (ROOT / "experiments" / "drift_probe").exists()
