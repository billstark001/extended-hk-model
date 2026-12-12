"""Method identity and actual-support persistence without historical data."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from common.experiments.plans import freeze_plan
from common.io.json import fingerprint
from common.io.records import write_record
from common.runtime.failures import ProtocolError
from experiments.paper_theory.evidence.bundle import Bundle, csv_rows, export_raw
from experiments.paper_theory.evidence.observations import actual_fields, comparison_fields
from theory.parameters import Parameters
from theory.runtime.archives import save_result
from theory.runtime.completed import cached
from theory.runtime.measure import measure_request
from theory.runtime.population import pair_identity


def moving_parameters(**options):
    return Parameters(opinion_method="measure_moving", bins=3, alpha=0.1, horizon=0.2, **options)


def test_moving_method_identifies_approximation_and_preserves_physical_clock():
    p = moving_parameters(dt=0.5, ratio=2)
    request = measure_request("moving", p)
    assert request["confidence_mode"] == "actual_support"
    assert request["dynamics"] == {
        "type": "hk", "opinion_method": "measure_moving", "tolerance": 0.4,
        "influence": 0.1, "rewiring_rate": 0.2,
    }
    assert request["steps"] == 4
    assert request["initial"]["type"] == "uniform"
    assert request["moving"] == {
        "representation_version": "moving_moment_v1", "supports_per_bin": 2,
        "hk_closure": "finite_count_gaussian", "structure_mode": "histogram_l0",
    }
    assert measure_request("cells", p, initial_mass=[0.2, 0.3, 0.5])["initial"]["type"] == "categorical"
    old = replace(p, opinion_method="measure")
    assert "moving" not in measure_request("old", old)
    assert "opinion_method" not in old.to_dict()
    assert not any(name.startswith("moving_") for name in old.to_dict())
    assert p.to_dict()["moving_representation_version"] == "moving_moment_v1"
    with pytest.raises(ValueError, match="unsupported moving"):
        replace(p, moving_hk_closure="bounded_gaussian").validate()


def test_actual_atomic_initial_state_preserves_joint_edge_law():
    p = moving_parameters(degree=1)
    edge = np.array([[0, 0.2], [0.8, 0]])
    request = measure_request("atoms", p, initial_positions=[-0.3, 0.3], initial_masses=[0.2, 0.8], initial_edge=edge)
    assert request["initial"]["type"] == "atoms"
    np.testing.assert_array_equal(request["initial"]["edge"], edge)
    with pytest.raises(ValueError, match="row sums"):
        measure_request("bad", p, initial_positions=[-0.3, 0.3], initial_masses=[0.2, 0.8], initial_edge=edge.T)
    with pytest.raises(ValueError, match="excludes initial_mass"):
        measure_request("bad", p, initial_mass=[1, 0, 0], initial_positions=[0], initial_masses=[1])
    with pytest.raises(ValueError, match="both positions and masses"):
        measure_request("bad", p, initial_positions=[0])


@pytest.mark.parametrize("version", ["moving_moment_hull_v1", "moving_linear_hull_v1", "moving_moment_source_v1"])
def test_independent_compression_controls_have_distinct_scientific_identity(version):
    p = moving_parameters(moving_representation_version=version)
    request = measure_request("control", p)
    assert request["moving"]["representation_version"] == version
    assert fingerprint(p.to_dict()) != fingerprint(moving_parameters().to_dict())


def test_pair_identity_separates_method_and_reuses_process_branches():
    p = moving_parameters()
    task = {
        "id": "branch", "kind": "micro", "parameters": p.to_dict(), "request_options": {},
        "initial": 0, "initial_seed": 7, "branch": 1, "process_seed": 11,
        "selection": "weighted", "roles": ["population"],
    }
    binding = {"source": "same-build"}
    identity = pair_identity(task, binding)
    assert identity == pair_identity({**task, "id": "other", "branch": 2, "process_seed": 12}, binding)
    assert fingerprint(identity) != fingerprint(pair_identity({**task, "parameters": replace(p, opinion_method="measure").to_dict()}, binding))


def _measure_result(moving):
    result = {
        "series": {"time": [0, 2], "node_energy": [0.5, 0.1], "edge_energy": [1.0, 0.2]},
        "diagnostics": {"converged": False, "executed_steps": 2, "max_node_mass_residual": 0, "max_fixed_degree_residual": 0},
        "snapshots": {
            "time": [0, 1], "rho": [[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]],
            "node_potential": [[8, 8, 8], [8, 8, 8]],
            "edge_potential": [[9, 9, 9], [9, 9, 9]],
            "node_energy": [0.5, 0.25], "edge_energy": [1, 0.75],
            "final_rho": [0.2, 0.3, 0.5], "final_edge": np.eye(3) / 3,
        },
    }
    if moving:
        result["snapshots"].update({
            "native_positions": [[-0.31, 0.31], [-0.29, 0.29]],
            "native_masses": [[0.2, 0.8], [0.2, 0.8]],
            "native_edge": [[[0, 0.2], [0.8, 0]], [[0, 0.2], [0.8, 0]]],
            "final_native_positions": [-0.29, 0.29], "final_native_masses": [0.2, 0.8],
            "final_native_edge": [[0, 0.2], [0.8, 0]],
            "moving_ledger_steps": [0, 1],
            "moving_ledgers": [{}, {"compressed": {"mass": 1.0}, "source_expected_first": [-0.29, 0.29]}],
        })
    return result


def test_npz_and_relocated_bundle_retain_native_shapes_and_actual_first_energy(tmp_path):
    p = moving_parameters(degree=1)
    tasks = [
        {"id": method, "kind": "measure", "parameters": replace(p, opinion_method=method).to_dict(), "request_options": {}, "roles": []}
        for method in ("measure", "measure_moving")
    ]
    source, output = tmp_path / "source", tmp_path / "bundle"
    freeze_plan(source / "plan.json", {"profile": "synthetic", "tasks": tasks})
    for task in tasks:
        save_result(source / "measure" / "raw" / (task["id"] + ".npz"), task, _measure_result(task["id"] == "measure_moving"))
    export_raw(source, output)
    task_rows = list(csv_rows(output / "data" / "tasks.csv"))
    assert task_rows[0]["opinion_method"] == ""
    assert task_rows[1]["opinion_method"] == "measure_moving"
    relocated = tmp_path / "relocated"
    output.rename(relocated)
    source.rename(tmp_path / "unavailable")
    bundle = Bundle(relocated)
    case = bundle.case(tasks[1])
    np.testing.assert_array_equal(case["node_energy"], [0.5, 0.25, 0.1])
    np.testing.assert_array_equal(case["edge_energy"], [1, 0.75, 0.2])
    assert case["snapshot_native_positions"].shape == (2, 2)
    assert case["snapshot_native_edge"].shape == (2, 2, 2)
    np.testing.assert_array_equal(case["final_native_positions"], [-0.29, 0.29])
    assert case["snapshot_moving_ledgers"][0] == {}
    assert case["snapshot_moving_ledgers"][1]["compressed"]["mass"] == 1.0
    assert json.loads(case["snapshot_moving_ledgers_json"][1])["source_expected_first"] == [-0.29, 0.29]
    np.testing.assert_array_equal(case["snapshot_moving_ledger_steps"], [0, 1])
    assert any("moving_ledgers_json" in name for name in bundle.dependencies(tasks)["files"])
    # Schema 1 remains readable through the compatibility reader.
    manifest = relocated / "data_manifest.json"
    payload = json.loads(manifest.read_text())
    payload["schema"] = 1
    manifest.write_text(json.dumps(payload))
    np.testing.assert_array_equal(Bundle(relocated).case(tasks[1])["snapshot_native_masses"], [[0.2, 0.8], [0.2, 0.8]])


def test_trace_bundle_retains_positions_projection_and_trace_identity(tmp_path):
    p = moving_parameters(degree=1)
    task = {
        "id": "micro", "kind": "micro", "parameters": p.to_dict(), "roles": [],
        "initial": 0, "initial_seed": 3, "process_seed": 4, "branch": 0,
    }
    frame = {
        "step": 0, "time": 0, "positions": [-0.27, 0.27], "rho": [0.2, 0.8], "edge": [0, 0.2, 0.8, 0],
        "projected_rho": [0.2, 0, 0.8], "projected_edge": [0, 0, 0.2, 0, 0, 0, 0.8, 0, 0],
        "node_energy": 0.1, "edge_energy": 0.2,
    }
    source, output = tmp_path / "raw", tmp_path / "portable"
    freeze_plan(source / "plan.json", {"profile": "synthetic", "tasks": [task]})
    pair = {"frames": [frame], "diagnostics": {}, "axis": [-2 / 3, 0, 2 / 3], "opinion_method": "measure_moving"}
    write_record(source / "micro" / "raw" / "micro.msgpack.lz4", task, {"initial_hash": "shared", "frames": [], "pair": pair})
    export_raw(source, output)
    restored = Bundle(output).record(task)["result"]["pair"]
    assert restored["opinion_method"] == "measure_moving"
    np.testing.assert_array_equal(restored["axis"], pair["axis"])
    np.testing.assert_array_equal(restored["frames"][0]["positions"], frame["positions"])
    rho, edge = comparison_fields(restored["frames"][0], 3)
    assert rho.shape == (3,) and edge.shape == (3, 3)
    positions, native_mass, native_edge = actual_fields(restored["frames"][0], 3)
    assert native_mass.shape == positions.shape == (2,)
    assert native_edge.shape == (2, 2)
    with pytest.raises(ValueError, match="explicit read-only"):
        comparison_fields({k: v for k, v in frame.items() if not k.startswith("projected_")}, 3)


def _large_ledger(bins=321):
    """Go-ledger-shaped transport fixture, not a simulated scientific state."""
    value = .12345678901234567
    row = {
        "bin": 0, "mass": value, "mean": value, "variance": value,
        "positions": [value] * 2, "masses": [value] * 2,
        "node_moment_residual": [value] * 3,
        "weighted_product_underflows": 0, "scaled_weight_underflows": 0,
    }
    return {
        "per_bin": [{**row, "bin": b} for b in range(bins)],
        **{name: [value] * (2 * bins) for name in (
            "source_expected_first", "source_expected_second", "source_projected_first", "source_projected_second",
        )},
    }


def test_b321_snapshot_ledger_exceeding_default_csv_cap_roundtrips(tmp_path):
    csv.field_size_limit(131072)
    bins = 321
    p = Parameters(opinion_method="measure_moving", bins=bins, alpha=.1, horizon=.2, degree=1)
    task = {"id": "large-ledger", "kind": "measure", "parameters": p.to_dict(), "request_options": {}, "roles": []}
    result = _measure_result(True)
    ledger = _large_ledger(bins)
    assert len(json.dumps(ledger, sort_keys=True)) > 131072
    result["snapshots"]["moving_ledgers"][1] = ledger
    projected = []
    for positions in result["snapshots"]["native_positions"]:
        rho = np.zeros(bins)
        for x, mass in zip(positions, [.2, .8]):
            rho[min(bins - 1, int((x + 1) * bins / 2))] += mass
        projected.append(rho)
    final_edge = np.zeros((bins, bins))
    indices = [min(bins - 1, int((x + 1) * bins / 2)) for x in result["snapshots"]["final_native_positions"]]
    final_edge[indices[0], indices[1]], final_edge[indices[1], indices[0]] = .2, .8
    result["snapshots"].update(
        rho=projected, final_rho=projected[-1],
        final_edge=final_edge,
        node_potential=np.zeros((2, bins)), edge_potential=np.zeros((2, bins)),
    )
    source, output = tmp_path / "raw", tmp_path / "portable"
    freeze_plan(source / "plan.json", {"profile": "synthetic", "tasks": [task]})
    save_result(source / "measure" / "raw" / (task["id"] + ".npz"), task, result)
    export_raw(source, output)
    source.rename(tmp_path / "unavailable")
    restored = Bundle(output).case(task)
    assert restored["snapshot_moving_ledgers"][1] == ledger
    assert len(restored["snapshot_moving_ledgers_json"][1]) > 131072


def test_existing_table_readers_retain_large_structured_cells(tmp_path):
    from common.io.tables import numeric_rows, write_csv
    from experiments.paper_theory.manuscript.reports.tables import read_table
    from experiments.paper_theory.reporting import read_csv

    ledger = _large_ledger()
    path = tmp_path / "family" / "analysis" / "large.csv"
    write_csv(path, [{"ledger": ledger}])
    for read in (lambda: numeric_rows(path), lambda: read_table(path), lambda: read_csv(tmp_path, "family", "large.csv")):
        csv.field_size_limit(131072)
        rows = read()
        assert json.loads(rows[0]["ledger"]) == ledger


def _cache_result(p, final_state):
    rho = np.full(p.bins, 1 / p.bins)
    result = {
        "series": {"time": [0, 1, 2], "node_energy": [.5, .3, .1], "edge_energy": [.5, .3, .1]},
        "diagnostics": {"converged": False, "executed_steps": 2, "stop_reason": "max_steps",
                        "max_node_mass_residual": 0, "max_fixed_degree_residual": 0},
        "snapshots": {},
    }
    if final_state:
        result["snapshots"].update(final_rho=rho, final_edge=p.degree * np.outer(rho, rho))
        if p.opinion_method == "measure_moving":
            mass = np.full(2 * p.bins, 1 / (2 * p.bins))
            result["snapshots"].update(final_native_positions=np.linspace(-.9, .9, 2 * p.bins),
                                       final_native_masses=mass, final_native_edge=p.degree * np.outer(mass, mass))
    return result


@pytest.mark.parametrize("method", ["measure", "measure_moving"])
@pytest.mark.parametrize("final_state", [False, True])
def test_cache_resumes_complete_results_with_optional_final_state(tmp_path, method, final_state):
    p = Parameters(opinion_method=method, bins=3, alpha=.1, horizon=.2, degree=1)
    task = {"id": "cache", "kind": "measure", "parameters": p.to_dict(), "request_options": {"final_state": final_state}, "roles": []}
    path = tmp_path / "cache.npz"
    result = _cache_result(p, final_state)
    save_result(path, task, result)
    assert cached(path, task, "measure")
    other_method = "measure_moving" if method == "measure" else "measure"
    other = {**task, "parameters": replace(p, opinion_method=other_method).to_dict()}
    with pytest.raises(ProtocolError, match="protocol differs"):
        cached(path, other, "measure")
    # Supplied final arrays remain subject to shape checks even if optional.
    result["snapshots"]["final_rho"] = [1]
    save_result(path, task, result)
    assert not cached(path, task, "measure")
    if final_state and method == "measure_moving":
        result = _cache_result(p, final_state)
        result["snapshots"]["final_native_positions"] = np.zeros((2, 3))
        save_result(path, task, result)
        assert not cached(path, task, "measure")


@pytest.mark.parametrize("method", ["measure", "measure_moving"])
def test_cache_rejects_partial_horizon_but_accepts_declared_adaptive_completion(tmp_path, method):
    p = Parameters(opinion_method=method, bins=3, alpha=.1, horizon=.2, degree=1)
    task = {"id": "partial", "kind": "measure", "parameters": p.to_dict(), "request_options": {"final_state": False}, "roles": []}
    result = _cache_result(p, False)
    for name in result["series"]:
        result["series"][name] = result["series"][name][:2]
    result["diagnostics"].update(executed_steps=1, stop_reason="partial_horizon")
    path = tmp_path / "partial.npz"
    save_result(path, task, result)
    assert not cached(path, task, "measure")
    adaptive = {**task, "request_options": {"final_state": False, "stopping": {"mode": "state_and_energy"}}}
    save_result(path, adaptive, result)
    assert not cached(path, adaptive, "measure")
    result["diagnostics"].update(converged=True, stop_reason="converged_state_and_energy")
    save_result(path, adaptive, result)
    assert cached(path, adaptive, "measure")
