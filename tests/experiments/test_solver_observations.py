"""Every complete method configuration remains distinct in shared diagnostics."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.paper_theory.evidence.solver_observations import tables
from theory.parameters import Parameters


def cases():
    parameters = Parameters(bins=2, horizon=.04, quadrature=3)
    common = dict(tau=np.array([0, .04]), node_energy=np.array([.2, .1]), edge_energy=np.array([.3, .15]),
                  diagnostics={}, final_rho=np.array([.5, .5]), final_edge=15 * np.full((2, 2), .25))
    result = [{**parameters.to_dict(), **common, "source": "fixed.npz"}]
    for version in ("moving_moment_v1", "moving_moment_hull_v1", "moving_linear_hull_v1", "moving_moment_source_v1"):
        method = replace(parameters, opinion_method="measure_moving", moving_representation_version=version)
        result.append({**method.to_dict(), **common, "source": version + ".npz",
                       "final_native_positions": np.array([-.3, .3]), "final_native_masses": np.array([.5, .5]),
                       "final_native_edge": 15 * np.full((2, 2), .25)})
    return result


def test_each_moving_representation_compares_with_the_fixed_baseline():
    selected = cases()
    summary, energy, comparisons = tables(selected)
    assert len(summary) == 5 and len(energy) == 10 and len(comparisons) == 4
    assert {row["moving_representation_version"] for row in comparisons} == {
        case["moving_representation_version"] for case in selected[1:]
    }
    assert all(row["reference_id"] == "fixed" and row["final_actual_w1"] == pytest.approx(.2) for row in comparisons)
    with pytest.raises(ValueError, match="duplicate scientific method"):
        tables([selected[0], selected[0]])


def test_energy_diagnostics_remain_available_when_final_states_were_not_recorded():
    selected = [{name: value for name, value in case.items() if not name.startswith("final_")} for case in cases()]
    summary, energy, comparisons = tables(selected)
    assert len(summary) == 5 and len(energy) == 10 and len(comparisons) == 4
    assert all(row["final_state_status"] == "not_recorded" and "native_slots" not in row for row in summary)
    assert all("final_actual_w1" not in row and row["node_energy_gap"] == 0 for row in comparisons)


def test_different_declared_initial_states_do_not_form_a_method_comparison():
    selected = cases()
    selected[0]["initial_specification"] = "one-law"
    for case in selected[1:]:
        case["initial_specification"] = "another-law"
    assert tables(selected)[2] == []


def test_independent_observation_protocols_do_not_collide_or_mix():
    selected = cases()
    other = [{**case, "source": "other_" + case["source"], "request_specification": "different"} for case in selected]
    summary, energy, comparisons = tables([*selected, *other])
    assert len(summary) == 10 and len(energy) == 20 and len(comparisons) == 8
    assert {row["request_specification"] for row in comparisons} == {"default", "different"}
