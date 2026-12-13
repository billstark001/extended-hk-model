"""Scientific accounting and sampling checks for the manuscript energy audit."""

from types import SimpleNamespace

import numpy as np
import pytest

from common.runtime.failures import ProtocolError
from experiments.paper_theory.evidence import energy_audit
from experiments.paper_theory.evidence.energy_audit import (
    audit_trace,
    conservation,
    design,
    manuscript_source,
    render_outputs,
)
from experiments.paper_theory.evidence.protocol import KERNELS
from theory.parameters import Parameters


def accounting_example():
    task = {
        "id": "audit", "source_task_id": "original",
        "parameters": {"alpha": 0.02, "dt": 1},
        "payload": {"request": {"steps": 2}},
    }
    frames = [
        {"step": k, "edge_energy": energy, "node_energy": energy / 2, "budget_rewire": rewiring, "budget_motion": motion}
        for k, energy, rewiring, motion in ((0, 1, 0, 0), (1, 0.92, -0.1, 0.02), (2, 0.86, -0.15, 0.01))
    ]
    result = {"frames": frames, "diagnostics": {"max_node_mass_residual": 1e-15, "max_fixed_degree_residual": 2e-14}}
    source = {"time": np.array([0, 1, 2]), "edge_energy": np.array([1, 0.92, 0.86]), "node_energy": np.array([0.5, 0.46, 0.43])}
    return task, result, source


def test_rewiring_loss_and_positive_cumulative_motion_are_reported_separately():
    task, result, source = accounting_example()
    row = audit_trace(task, result, source, 1e-12)
    assert row["max_abs_budget_residual"] < 1e-15
    assert row["positive_rewiring_increments"] == 0
    assert not row["positive_cumulative_rewiring"]
    assert row["positive_final_motion"] and row["positive_motion_at_any_step"]
    assert row["max_edge_energy_source_prefix_gap"] == 0
    assert row["max_node_energy_source_prefix_gap"] == 0
    assert row["physical_opportunities"] == 2 and row["saved_states"] == 3


def test_unsaved_opportunities_cannot_pass_as_a_full_step_sign_audit():
    task, result, source = accounting_example()
    result["frames"] = result["frames"][::2]
    with pytest.raises(ProtocolError, match="every physical opportunity"):
        audit_trace(task, result, source, 1e-12)


def test_intermediate_budget_failure_is_not_hidden_by_a_closed_final_budget():
    task, result, source = accounting_example()
    result["frames"][1]["edge_energy"] += 0.001
    row = audit_trace(task, result, source, 1e-12)
    assert abs(row["final_budget_residual"]) < 1e-15
    assert row["max_abs_budget_residual"] == pytest.approx(0.001)


def test_positive_rewiring_step_is_detected_even_when_cumulative_rewiring_is_negative():
    task, result, source = accounting_example()
    result["frames"][2].update(budget_rewire=-0.09, edge_energy=0.92, node_energy=0.46)
    row = audit_trace(task, result, source, 1e-12)
    assert row["positive_rewiring_increments"] == 1
    assert not row["positive_cumulative_rewiring"]


def test_nonfinite_budget_cannot_pass_as_a_zero_sign_violation_count():
    task, result, source = accounting_example()
    result["frames"][1]["budget_rewire"] = float("nan")
    with pytest.raises(ProtocolError, match="nonfinite"):
        audit_trace(task, result, source, 1e-12)


def test_changed_reference_trajectory_remains_visible_in_prefix_comparison():
    task, result, source = accounting_example()
    source["edge_energy"][1] += 0.01
    assert audit_trace(task, result, source, 1e-12)["max_edge_energy_source_prefix_gap"] == pytest.approx(0.01)


def test_strict_main_cohort_separates_quadrature_and_step_controls():
    task = {"kind": "measure", "parameters": {"alpha": 0.02, "bins": 161, "degree": 15, "recommendations": 10, "dt": 1, "quadrature": 9}}
    assert manuscript_source(task, strict=False)
    assert not manuscript_source(task)
    task["parameters"].update(quadrature=33, dt=0.5)
    assert manuscript_source(task, strict=False)
    assert not manuscript_source(task)


def moving_source(tmp_path):
    tasks = []
    for rule in ("hk", "deffuant"):
        for recommender, steepness in KERNELS:
            p = Parameters(dynamics=rule, recommender=recommender, steepness=steepness, epsilon=.2,
                           opinion_tolerance=.2, alpha=.02, bins=241, quadrature=33, horizon=480,
                           opinion_method="measure_moving", moving_representation_version="moving_moment_hull_v1")
            tasks.append({"id": f"{rule}_{recommender}_{steepness}", "kind": "measure", "parameters": p.to_dict(),
                          "roles": ["effects"], "request_options": {"max_request_working_set_bytes": 1 << 30}})
    (tmp_path / "data_manifest.json").write_text("{}")
    diagnostics = {"executed_steps": 6000, "max_node_mass_residual": 1e-13, "max_fixed_degree_residual": 1e-12}
    return SimpleNamespace(root=tmp_path, plan={"tasks": tasks, "plan_fingerprint": "source"},
                           manifest={"records": {t["id"]: {"diagnostics": diagnostics} for t in tasks},
                                     "provenance": [{"id": t["id"], "path": "original", "sha256": "digest"} for t in tasks]})


def test_moving_design_replays_source_physics_and_records_every_opportunity(tmp_path):
    bundle = moving_source(tmp_path)
    plan = design(bundle, [.2], [2], 30, bins=241, opinion_method="measure_moving")
    assert len(plan["tasks"]) == 10
    assert plan["bins"] == 241 and plan["opinion_method"] == "measure_moving"
    assert "compression" in plan["motion_definition"]
    for task in plan["tasks"]:
        p, request = task["parameters"], task["payload"]["request"]
        assert p["opinion_tolerance"] == .2
        assert p["moving_representation_version"] == "moving_moment_hull_v1"
        assert request["record_every"] == 1 and request["steps"] == 1500
        assert request["stopping"]["mode"] == "fixed_steps"
        assert request["max_request_working_set_bytes"] == 1 << 30
        assert request["confidence_mode"] == "actual_support"
        assert request["initial"]["type"] == "uniform"
    with pytest.raises(ProtocolError, match="missing source settings"):
        design(bundle, [.2], [2], 30)


def test_conservation_keeps_moving_resolution_and_control_cohorts_separate(tmp_path):
    bundle = moving_source(tmp_path)
    base = bundle.plan["tasks"][0]
    for identifier, change in (("q9", {"quadrature": 9}), ("other_grid", {"bins": 161}),
                               ("fixed", {"opinion_method": "measure"})):
        bundle.plan["tasks"].append({**base, "id": identifier, "parameters": {**base["parameters"], **change}})
        bundle.manifest["records"][identifier] = bundle.manifest["records"][base["id"]]
        bundle.manifest["provenance"].append({"id": identifier, "path": "original", "sha256": "digest"})
    rows = conservation(bundle, [.2], bins=241, opinion_method="measure_moving")
    assert len(rows) == 11
    assert sum(r["strict_main_dt1_Q33"] for r in rows) == 10
    assert all(r["bins"] == 241 and r["opinion_method"] == "measure_moving" for r in rows)


def test_residual_table_uses_strict_long_cohort_and_plot_names_compression(tmp_path):
    plan = {"epsilons": [.4], "horizon_tau": 30, "opinion_method": "measure_moving"}
    summary = [{"epsilon": .4, "max_abs_budget_residual": 1e-15}]
    masses = [{"epsilon": .4, "cohort": "strict_dt1_Q33", "max_node_mass_residual": 2e-13, "max_fixed_degree_residual": 3e-12},
              {"epsilon": .4, "cohort": "all_alpha002_B241", "max_node_mass_residual": .1, "max_fixed_degree_residual": .2}]
    rows = [{"epsilon": .4, "dynamics": rule, "final_rewiring_budget": -.1, "final_motion_budget": .01} for rule in ("hk", "deffuant")]
    curves = {.4: {"tau": [0, 30], "change": [0, -.09], "rewiring": [0, -.1], "motion": [0, .01]}}
    render_outputs(tmp_path, plan, rows, summary, masses, curves)
    tex = (tmp_path / "accounting_residuals.tex").read_text()
    assert r"2.00\times10^{-13}" in tex and r"3.00\times10^{-12}" in tex
    assert (tmp_path / "energy_accounting.pdf").is_file() and (tmp_path / "energy_accounting.png").is_file()
    assert "common moving-support compression" in (tmp_path / "energy_accounting.txt").read_text()


def test_plan_only_exports_existing_conservation_without_building(tmp_path, monkeypatch):
    bundle = moving_source(tmp_path)
    bundle.close = lambda: None
    monkeypatch.setattr(energy_audit, "Bundle", lambda path: bundle)
    monkeypatch.setattr(energy_audit, "build", lambda *args: pytest.fail("plan must not build a solver"))
    output = tmp_path / "audit"
    energy_audit.main(["--source-bundle", str(tmp_path), "--run-dir", str(output),
                       "--epsilons", ".2", "--ratios", "2", "--bins", "241",
                       "--opinion-method", "measure_moving", "--plan-only"])
    assert (output / "plan.json").is_file()
    assert (output / "main_conservation_by_epsilon.csv").is_file()
    assert (output / "source_conservation_summary.json").is_file()
    assert not (output / "raw").exists()
