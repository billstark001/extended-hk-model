"""Formal population plots preserve estimates and audit display-only offsets."""

from copy import deepcopy
from itertools import product

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from experiments.paper_theory.evidence.population_release_figures import (
    AREA_METRICS,
    FORMAL_KERNELS,
    LEFT_LOG2_OFFSETS,
    MARKER_SIZE,
    METRICS,
    POPULATIONS,
    RECOMMENDERS,
    RIGHT_LOG2_OFFSETS,
    RULES,
    render,
    render_tables,
    validate_inputs,
)
from experiments.paper_theory.evidence.population_release import GROUP_TABLE, PROCESS_TABLE, SUMMARY_TABLE


def inputs():
    summary, groups = [], []
    for metric, rule, rec, population in product(METRICS, RULES, RECOMMENDERS, POPULATIONS):
        identity = {"metric": metric, "rule": rule, "recommender": rec, "population": population}
        center = 1.0 if metric in ("theta_node", "theta_edge") else -.3 if metric == "delta" else .2
        values = center + np.arange(4) * .02 + population / 100000
        confirmed = metric in AREA_METRICS
        for initial, value in enumerate(values):
            groups.append({**identity, "initial": initial, "value": float(value),
                           "confirmed_count": 3 if initial == 0 else 4,
                           "confirmed_total": 4})
        summary.append({**identity, "mean": float(values.mean()), "se": float(values.std(ddof=1) / 2),
                        "n_initial": 4, "processes_per_initial": 4, "n_process": 16,
                        "confirmed_count": 15 if confirmed else "", "confirmed_total": 16 if confirmed else ""})
    return summary, groups


def test_formal_renderer_keeps_three_laws_five_sizes_sem_and_own_windows(tmp_path):
    summary, groups = inputs()
    result = render(summary, groups, tmp_path, protocol={"maximum_tau": 400, "epsilon": .4, "ratio": 2,
                                                      "window_policy": "own_observed", "structure_observation": "own_terminal"})
    assert result["layout"]["shape"] == [2, 4]
    validation = result["layout"]["artist_validation"]
    assert validation["verified_mean_SEM_artists"] == 150
    assert validation["verified_solid_markers"] == 150
    assert validation["max_abs_artist_coordinate_error"] == 0
    assert validation["SEM_endpoints_clipped"] == 0
    assert all(row["solid"] and row["marker_size_pt"] == 3.1 / 2 for row in validation["points"])
    assert result["layout"]["marker_size_pt"] == MARKER_SIZE == 1.55
    assert "unconfirmed" not in result["caption"].lower()
    for point in validation["points"]:
        offset = (LEFT_LOG2_OFFSETS[(point["rule"], point["recommender"])] if point["metric"] in METRICS[:2]
                  else RIGHT_LOG2_OFFSETS[point["recommender"]])
        assert point["display_log2_offset"] == offset
        assert point["display_population"] == point["population"] * 2. ** offset
        expected = next(row for row in summary if all(row[name] == point[name]
                        for name in ("metric", "rule", "recommender", "population")))
        assert (point["mean"], point["se"]) == (expected["mean"], expected["se"])
    assert len(set(LEFT_LOG2_OFFSETS.values())) == 6
    assert len(set(RIGHT_LOG2_OFFSETS.values())) == 3
    assert {row["population"] for row in validation["points"]} == set(POPULATIONS)
    assert {row["recommender"] for row in validation["points"]} == set(RECOMMENDERS)
    assert "actual terminal state" in result["caption"]
    assert "guarded tail-median" in result["caption"] and "terminal times may differ" in result["caption"]
    assert all((tmp_path / name).is_file() for name in result["files"])


def test_missing_condition_wrong_sem_or_duplicate_initial_is_rejected():
    summary, groups = inputs()
    with pytest.raises(ValueError, match="150 unique"):
        validate_inputs(summary[:-1], groups)
    changed = deepcopy(summary)
    changed[0]["se"] *= 2
    with pytest.raises(ValueError, match="mean/SEM"):
        validate_inputs(changed, groups)
    changed_groups = deepcopy(groups)
    changed_groups[1]["initial"] = 0
    with pytest.raises(ValueError, match="unique and complete"):
        validate_inputs(summary, changed_groups)


def test_renderer_does_not_require_plateau_confirmation_columns():
    summary, groups = inputs()
    for row in (*summary, *groups):
        row.pop("confirmed_count")
        row.pop("confirmed_total")
    data, validation = validate_inputs(summary, groups)
    assert len(data) == validation["summary_rows"] == 150


def test_a_common_window_protocol_cannot_be_mislabeled_as_terminal(tmp_path):
    summary, groups = inputs()
    with pytest.raises(ValueError, match="own observed windows"):
        render(summary, groups, tmp_path, protocol={"window_policy": "common_tau120", "structure_observation": "fixed_tau120"})


@pytest.mark.parametrize("table", (PROCESS_TABLE, GROUP_TABLE, SUMMARY_TABLE))
@pytest.mark.parametrize("recommender", ("opinion_random", "structure_random_l0"))
def test_public_layout_rejects_wrong_recommendation_exponents_in_every_table(tmp_path, table, recommender):
    summary, groups = inputs()
    processes = [{"rule": rule, "recommender": rec, "population": n, "initial": g, "branch": b,
                  "process_id": f"{rule}:{rec}:{n}:{g}:{b}", "initial_hash": f"N{n}:initial{g}",
                  "observation_tau": 2.06, "maximum_tau": 400}
                 for rule, rec, n, g, b in product(RULES, RECOMMENDERS, POPULATIONS, range(4), range(4))]
    tables = {PROCESS_TABLE: processes, GROUP_TABLE: groups, SUMMARY_TABLE: summary}
    for rows in tables.values():
        for row in rows:
            row.update(epsilon=.4, steepness=FORMAL_KERNELS[row["recommender"]],
                       window_policy="own_observed", structure_observation="own_terminal")
    next(row for row in tables[table] if row["recommender"] == recommender)["steepness"] = 1.
    with pytest.raises(ValueError, match="recommendation exponents in every analysis table"):
        render_tables(tables, tmp_path)
    assert not list(tmp_path.glob("population.*"))
