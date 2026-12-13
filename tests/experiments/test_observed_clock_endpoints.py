"""Observed finite-window clocks do not depend on a batch stopping flag."""

from dataclasses import asdict

import numpy as np
import pytest

from experiments.paper_theory.evidence.analyze import clock_rows, recommendation_rows
from theory.parameters import Parameters
from theory.release import release_clock


def protocol(adaptive):
    result = {
        "prefix_taus": [30.0, 120.0, 240.0, 480.0],
        "plateau_window_tau": 20.0,
        "minimum_plateau_tau": 120.0,
        "plateau_relative_tolerance": 1e-4,
    }
    if adaptive is not None:
        result["adaptive_measure_stopping"] = adaptive
    return result


@pytest.mark.parametrize("adaptive", [False, None, True])
def test_early_endpoint_is_retained_alongside_prefixes_for_every_protocol(adaptive):
    time = np.linspace(0, 159.8, 800)
    energies = {"node": 0.2 + np.exp(-time / 7), "edge": 0.1 + np.exp(-time / 3)}
    rows = clock_rows(time, energies, protocol(adaptive), {"id": "early", "horizon": 480.0})

    for channel, values in energies.items():
        selected = [row for row in rows if row["channel"] == channel]
        assert [row["horizon_tau"] for row in selected] == [30.0, 120.0, 159.8]
        endpoint, = [row for row in selected if row["is_observed_endpoint"]]
        assert endpoint["mean_tau"] == release_clock(time, values).area
        assert endpoint["fraction_of_long_area"] == 1
        assert all(row["reference_horizon_tau"] == 159.8 for row in selected)
        assert all(row["unobserved_prefix_taus"] == "240.0,480.0" for row in selected)
        assert all(row["horizon"] == 480.0 for row in selected)


@pytest.mark.parametrize("observed,expected", [
    (120.0, [30.0, 120.0]),
    (480.0, [30.0, 120.0, 240.0, 480.0]),
])
def test_endpoint_already_in_prefixes_is_not_duplicated(observed, expected):
    time = np.linspace(0, observed, 1000)
    rows = clock_rows(time, {"node": np.exp(-time / 5)}, protocol(False), {})
    assert [row["horizon_tau"] for row in rows] == expected
    assert sum(row["is_observed_endpoint"] for row in rows) == 1


def test_micro_only_aggregate_protocol_does_not_remove_recommendation_confidences():
    time = np.linspace(0, 159.8, 800)
    rows = []
    for epsilon in (0.2, 0.4, 0.8):
        parameters = asdict(Parameters(epsilon=epsilon, opinion_tolerance=epsilon,
                                      recommender="random", steepness=1.0))
        rows.extend(clock_rows(time, {"node": np.exp(-time / 7), "edge": np.exp(-time / 3)},
                               protocol(False), {**parameters, "id": f"case-{epsilon}", "roles": "effects"}))

    ratios = recommendation_rows(rows)
    assert sorted(row["epsilon"] for row in ratios) == [0.2, 0.4, 0.8]
    assert all(row["observed_horizon_tau"] == 159.8 for row in ratios)
    assert all(np.isfinite(row["delta"]) for row in ratios)
