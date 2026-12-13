"""Finite-step comparison identities, sustained rises and portable figure inputs."""

import json
import shutil
from copy import deepcopy

import numpy as np
import pytest

from common.experiments.plans import freeze_plan
from common.io.json import atomic_json, sha
from common.io.records import write_record
from common.runtime.failures import ProtocolError
from experiments.paper_theory.evidence import channel_diagnostics as channel
from experiments.paper_theory.evidence.channel_diagnostic_figures import plot


def example(task, *, monotone=False):
    energies = np.array([1., .8, .82, .85, .84]) if not monotone else np.array([1., .8, .7, .6, .5])
    rewiring = np.array([0., -.2, -.22, -.24, -.26])
    motion = energies - energies[0] - rewiring
    frames = [{"step": i, "edge_energy": float(e), "node_energy": float(e / 2),
               "budget_rewire": float(r), "budget_motion": float(m)}
              for i, (e, r, m) in enumerate(zip(energies, rewiring, motion))]
    return {"frames": frames, "diagnostics": {
        "max_node_mass_residual": 1e-15, "max_fixed_degree_residual": 2e-14, "backend": "fixture",
    }}


def sources(tmp_path, *, monotone=False):
    plan = channel.design(horizon=.08, bins=3)
    roots = []
    for method in channel.METHODS.values():
        root = tmp_path / method
        tasks = [task for task in plan["tasks"] if task["parameters"]["opinion_method"] == method]
        frozen = freeze_plan(root / "plan.json", {**plan, "tasks": tasks})
        binary = root / "build" / "paper-theory-engine"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"fixture executable, never launched")
        manifest = {"binary_sha256": sha(binary), "source_fingerprint": "fixture-source"}
        atomic_json(root / "build" / "manifest.json", manifest)
        atomic_json(root / "binding.json", {**manifest, "plan_fingerprint": frozen["plan_fingerprint"]})
        raw_hashes = {}
        for task in tasks:
            path = root / "raw" / (task["id"] + ".msgpack.lz4")
            write_record(path, task, example(task, monotone=monotone))
            # Original Windows audit provenance uses native separators.
            raw_hashes[str(path.relative_to(root)).replace("/", "\\")] = sha(path)
        atomic_json(root / "provenance.json", {"raw_record_sha256": raw_hashes})
        roots.append(root)
    return roots


def test_source_only_design_has_180_distinct_tasks_and_preserves_physics(tmp_path, monkeypatch):
    monkeypatch.setattr(channel, "build", lambda *args: pytest.fail("planning must not build a solver"))
    plan = channel.main(["plan", "--run-dir", str(tmp_path / "fresh")])
    assert len(plan["tasks"]) == len({task["id"] for task in plan["tasks"]}) == 180
    assert not (tmp_path / "fresh" / "raw").exists()
    coordinates = {}
    for task in plan["tasks"]:
        p, request = task["parameters"], task["payload"]["request"]
        assert p["bins"] == 241 and p["quadrature"] == 33 and p["horizon"] == 30
        assert p["opinion_tolerance"] == p["epsilon"]
        assert request["steps"] == 1500 and request["record_every"] == 1
        assert request["stopping"]["mode"] == "fixed_steps" and task["payload"]["budgets"]
        method = p["opinion_method"]
        coordinates.setdefault(channel.coordinate(p), {})[method] = {
            key: value for key, value in p.items() if key != "opinion_method" and not key.startswith("moving_")
        }
    assert len(coordinates) == 90
    assert all(row["measure"] == row["measure_moving"] for row in coordinates.values())


def test_statistics_distinguish_local_steps_cumulative_budget_and_sustained_window():
    task = channel.design(horizon=.08, bins=3)["tasks"][0]
    row, steps, curve = channel.trace_statistics(task, example(task))
    assert row["positive_energy_steps"] == 2 and row["positive_energy_runs"] == 1
    assert row["longest_positive_run_steps"] == 2
    assert row["longest_positive_run_tau"] == pytest.approx(.04)
    assert row["drawup_fraction"] == pytest.approx(.05)
    assert row["positive_variation_fraction"] == pytest.approx(.05)
    assert (row["drawup_start_step"], row["drawup_end_step"]) == (1, 3)
    assert row["positive_final_motion"] and row["positive_rewiring_steps"] == 0
    assert row["max_abs_budget_residual"] < 1e-15
    assert [step["step_end"] for step in steps] == [2, 3]
    assert np.array_equal(curve["tau"], np.arange(5) * .02)


@pytest.mark.parametrize("change, message", [("missing", "every physical opportunity"), ("nonfinite", "nonfinite")])
def test_missing_or_nonfinite_steps_cannot_become_zero_rebounds(change, message):
    task = channel.design(horizon=.08, bins=3)["tasks"][0]
    result = example(task)
    if change == "missing":
        result["frames"].pop(2)
    else:
        result["frames"][2]["budget_motion"] = float("nan")
    with pytest.raises(ProtocolError, match=message):
        channel.trace_statistics(task, result)


def test_existing_sources_keep_tasks_producers_and_render_after_relocation(tmp_path):
    roots = sources(tmp_path)
    source_hashes = [sha(root / "plan.json") for root in roots]
    analysis = tmp_path / "analysis"
    summary = channel.analyze(roots, analysis, horizon=.08, bins=3)
    assert [sha(root / "plan.json") for root in roots] == source_hashes
    assert summary["results"]["fixed"]["trajectories"] == 90
    assert summary["results"]["moving"]["positive_energy_steps"] == 180
    _, rows, curves, manifest = channel.read_analysis(analysis)
    assert {row["producer_binary_sha256"] for row in rows} == {sha(roots[0] / "build" / "paper-theory-engine")}
    assert {row["id"] for row in rows} == {task["id"] for root in roots
                                         for task in json.loads((root / "plan.json").read_text())["tasks"]}
    assert curves["fixed_window_tau"].tolist() == [.02, .04, .06]
    assert curves["fixed_window_edge_energy_percent"][-1] == pytest.approx(5)
    assert len(manifest["sources"]) == 2
    moved = tmp_path / "relocated" / "portable"
    shutil.copytree(analysis, moved)
    for root in roots:
        root.rename(root.with_name(root.name + "-disconnected"))
    figure = plot(moved)
    assert figure.is_file() and figure.with_suffix(".png").is_file()
    (moved / "summary.json").write_text("{}")
    with pytest.raises(ProtocolError, match="product changed"):
        channel.read_analysis(moved)


def test_analysis_rejects_changed_binary_and_incomplete_or_duplicate_cohorts(tmp_path):
    roots = sources(tmp_path)
    binary = roots[0] / "build" / "paper-theory-engine"
    old = binary.read_bytes()
    binary.write_bytes(b"different binary")
    with pytest.raises(ProtocolError, match="producer binary changed"):
        channel.analyze(roots, tmp_path / "bad", horizon=.08, bins=3)
    binary.write_bytes(old)
    with pytest.raises(ProtocolError, match="incomplete"):
        channel.analyze(roots[:1], tmp_path / "partial", horizon=.08, bins=3)
    with pytest.raises(ProtocolError, match="duplicate"):
        channel.analyze([*roots, roots[0]], tmp_path / "duplicate", horizon=.08, bins=3)


def test_no_positive_drawup_is_reported_and_drawn_without_invented_window(tmp_path):
    roots = sources(tmp_path, monotone=True)
    analysis = tmp_path / "analysis"
    summary = channel.analyze(roots, analysis, horizon=.08, bins=3)
    assert summary["results"]["fixed"]["trajectories_with_energy_increase"] == 0
    assert summary["results"]["moving"]["drawup_fraction"] == 0
    plot(analysis)
    caption = (analysis / "figures" / "channel_diagnostics.txt").read_text()
    assert "No positive drawup was recorded" in caption
    assert (analysis / "figures" / "channel_diagnostics.pdf").is_file()


def test_physical_parameter_or_initialization_change_cannot_join_comparison():
    task = channel.design(horizon=.08, bins=3)["tasks"][0]
    expected = {("fixed", channel.coordinate(task["parameters"])): channel.Parameters(**task["parameters"])}
    changed = deepcopy(task)
    changed["payload"]["request"]["initial"]["probabilities"] = [.5, .25, .25]
    with pytest.raises(ProtocolError, match="request initial differs"):
        channel._validate_parameters(changed, expected)
    changed = deepcopy(task)
    changed["parameters"]["opinion_tolerance"] = .4
    with pytest.raises(ProtocolError, match="parameters differ"):
        channel._validate_parameters(changed, expected)


def test_horizon_and_full_scientific_request_are_validated():
    with pytest.raises(ValueError, match="multiple"):
        channel.design(horizon=30.0001)
    task = channel.design(horizon=.08, bins=3)["tasks"][0]
    expected = {("fixed", channel.coordinate(task["parameters"])): channel.Parameters(**task["parameters"])}
    for block, name, wrong in (("dynamics", "type", "deffuant"),
                               ("recommender", "random_ratio", .5),
                               ("resolution", "confidence_quadrature_points", 2)):
        changed = deepcopy(task)
        changed["payload"]["request"][block][name] = wrong
        with pytest.raises(ProtocolError, match="request .* differs"):
            channel._validate_parameters(changed, expected)


def test_portable_manifest_cannot_omit_a_product_hash(tmp_path):
    roots = sources(tmp_path)
    output = tmp_path / "analysis"
    channel.analyze(roots, output, horizon=.08, bins=3)
    manifest = json.loads((output / "analysis_manifest.json").read_text())
    manifest["products"].pop("trajectories.csv")
    atomic_json(output / "analysis_manifest.json", manifest)
    with pytest.raises(ProtocolError, match="every required product"):
        channel.read_analysis(output)
