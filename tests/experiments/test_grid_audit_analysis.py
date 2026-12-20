"""Fixed-process conditional comparisons for the moving-support grid study."""

import json
from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from experiments.paper_theory.evidence.grid_audit_analysis import analysis_rows
from theory.grid_statistics import conditional_w1_statistics, project_node_mass
from theory.parameters import Parameters


def cohort(*, processes=2, initials=1, epsilons=(0.4,)):
    """Tiny curves with one exact zero crossing in the difference of node energies."""
    plan = {
        "epsilons": epsilons,
        "initials": initials,
        "processes_per_initial": processes,
        "bins": [3, 6],
        "reference_bins": 6,
        "comparison_bins": 3,
        "horizon_tau": 0.04,
        "analysis_protocol": {"bootstrap_samples": 30, "bootstrap_seed": 12, "confidence_level": 0.95},
        "tasks": [],
    }
    records = []
    for eps, initial in product(epsilons, range(initials)):
        settings = [("micro_only", 6, j) for j in range(processes)] + [("pair_only", b, 0) for b in plan["bins"]]
        for kind, b, branch in settings:
            task = {
                "id": f"{kind}_{eps}_{initial}_{branch}_{b}",
                "kind": kind,
                "branch": branch,
                "initial": initial,
                "initial_seed": 17000 + initial,
                "process_seed": 24000 + branch,
                "parameters": Parameters(
                    epsilon=eps,
                    opinion_tolerance=eps,
                    opinion_method="measure_moving",
                    dynamics="hk",
                    recommender="random",
                    bins=b,
                    population=500,
                    ratio=10,
                    alpha=0.02,
                    quadrature=33,
                    horizon=plan["horizon_tau"],
                    dt=1,
                    record_tau=0.02,
                ).to_dict(),
            }
            frames = [{"step": i, "time": float(i)} for i in range(3)]
            result = {"initial_hash": f"physical_{initial}"}
            if kind == "micro_only":
                result["frames"] = frames
                for i, node in enumerate((1, 0.25 if branch else 0.75, 0.5)):
                    frames[i].update(exact_node_energy=node, exact_edge_energy=2 - i)
                frames[-1]["rho"] = [0, 0, 0, 0, 0, 1] if branch else [1, 0, 0, 0, 0, 0]
            else:
                result["pair"] = {"frames": frames}
                for i, node in enumerate((1, 0.25, 0.75)):
                    frames[i].update(node_energy=node, edge_energy=2 - i)
                frames[-1]["rho"] = [1]  # Native weight at a moving atom, never a histogram.
                frames[-1]["projected_rho"] = [0, 1, 0] if b == 3 else [0.5, 0, 0, 0, 0, 0.5]
            records.append({"task": task, "result": result})
            plan["tasks"].append(deepcopy(task))
    return plan, records


def test_w1_uses_common_projected_mean_and_complete_curve_energy_crossings():
    plan, records = cohort()
    fields = []
    coarse, fine = analysis_rows(plan, records, fields=fields)
    assert coarse["w1"] == pytest.approx(2 / 3)
    assert fine["w1"] == pytest.approx(0)
    assert fine["w1_upper"] > 0
    # Integrate the piecewise linear difference [0, -.25, +.25] exactly.
    # Applying the trapezoid rule after taking absolute values would give .1875.
    assert coarse["integrated_absolute_gap_node"] == pytest.approx(0.005)
    assert coarse["d_node"] == pytest.approx(0.125)
    assert coarse["d_edge"] == pytest.approx(0)
    assert coarse["micro_relaxation_node"] == pytest.approx(0.01)
    assert coarse["relaxation_node"] == pytest.approx(-0.03)
    assert coarse["micro_relaxation_edge"] == pytest.approx(0.02)
    assert len(fields) == 6
    assert [f["micro_mean_mass"] for f in fields[:3]] == pytest.approx([0.5, 0, 0.5])
    assert [f["map_mass"] for f in fields[3:]] == pytest.approx([0.5, 0, 0.5])
    assert coarse["d_node_upper"] == fine["d_node_upper"]
    json.dumps([coarse, fine], allow_nan=False)


def test_grouping_uses_epsilon_initial_and_grid_irrespective_of_record_order():
    plan, records = cohort(epsilons=(0.2, 0.8), initials=2)
    rows = analysis_rows(plan, reversed(records))
    assert rows == analysis_rows(plan, records)
    assert [(r["epsilon"], r["initial"], r["bins"]) for r in rows] == list(product((0.2, 0.8), range(2), (3, 6)))
    assert all(r["initial_hash"] == f"physical_{r['initial']}" and r["processes"] == 2 for r in rows)


def test_weak_release_and_nonidentifiable_intervals_are_null():
    plan, records = cohort(processes=1)
    for record in records:
        if record["task"]["kind"] == "pair_only":
            for f in record["result"]["pair"]["frames"]:
                f["node_energy"] = 1
    row = analysis_rows(plan, records)[0]
    for metric in ("w1", "d_node", "d_edge", "micro_relaxation_node", "micro_relaxation_edge"):
        assert row[metric + "_lower"] is row[metric + "_upper"] is None
    assert row["relaxation_node"] is None and row["relaxation_node_status"] == "weak_release"
    assert row["d_node"] > 0
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize(
    "failure", ["missing", "duplicate", "seed", "initial", "projection", "mass", "endpoint", "grid"]
)
def test_reject_misaligned_or_partial_cohort_before_export(failure):
    plan, records = cohort()
    endpoint = records[-1]["result"]["pair"]["frames"][-1]
    if failure == "missing":
        records.pop()
    elif failure == "duplicate":
        records.append(records[0])
    elif failure == "seed":
        plan["tasks"][1]["process_seed"] = records[1]["task"]["process_seed"] = records[0]["task"]["process_seed"]
    elif failure == "initial":
        records[-1]["result"]["initial_hash"] = "other"
    elif failure == "projection":
        del endpoint["projected_rho"]
    elif failure == "mass":
        endpoint["projected_rho"] = [0.5] * 6
    elif failure == "endpoint":
        endpoint.update(step=3, time=3.0)
    elif failure == "grid":
        plan["tasks"][-1]["parameters"]["ratio"] = records[-1]["task"]["parameters"]["ratio"] = 2.0
    fields = []
    with pytest.raises(ValueError):
        analysis_rows(plan, records, fields=fields)
    assert not fields


def test_non_nested_mass_transfer_conserves_cell_probabilities():
    masses = project_node_mass([0.2, 0.6, 0.2], 3, 2)
    np.testing.assert_allclose(masses, [0.5, 0.5])
    weights = [[1, 0], [0.5, 0.5], [0, 1]]
    result = conditional_w1_statistics([[1, 0], [0, 1]], masses, weights)
    assert result["w1"] == pytest.approx(0)
    assert result["w1_upper"] == pytest.approx(0.5)


def test_physical_initial_state_cannot_count_twice():
    plan, records = cohort(initials=2)
    for record in records:
        record["result"]["initial_hash"] = "one_start"
    with pytest.raises(ValueError, match="distinct initial labels"):
        analysis_rows(plan, records)


def test_nonpositive_initial_energy_keeps_raw_error_without_normalization():
    plan, records = cohort()
    for record in records:
        for frame in record["result"].get("frames", []):
            frame["exact_edge_energy"] = 0.0
    row = analysis_rows(plan, records)[0]
    assert row["d_edge_status"] == "nonpositive_reference_initial_energy"
    assert row["d_edge"] is row["d_edge_lower"] is row["d_edge_upper"] is None
    assert row["d_edge_valid_fraction"] == 0
    assert row["integrated_absolute_gap_edge"] == pytest.approx(0.04)
    assert row["micro_relaxation_edge"] is None
    json.dumps(row, allow_nan=False)
