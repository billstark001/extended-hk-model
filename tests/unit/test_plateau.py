"""Hand-calculable plateau departures, censoring and observation resolution."""

import numpy as np
import pytest

from common.plateau import PlateauRule, describe, window_quality


@pytest.mark.parametrize(
    "curve,status,stop,censored",
    [
        (np.ones(128), "quasi_plateau_right_censored", 128, True),
        (np.r_[np.ones(32), np.full(96, 0.5)], "quasi_plateau_then_decline", 32, False),
        (np.r_[np.ones(32), np.full(96, 1.5)], "quasi_plateau_then_rise", 32, False),
        (np.r_[np.ones(8), np.full(120, 0.5)], "early_transition", 8, False),
        (np.zeros(128), "zero_reference", None, True),
        (np.ones(4), "insufficient_support", None, True),
    ],
)
def test_known_endpoints(curve, status, stop, censored):
    result = describe(curve)
    assert (result["status"], result["plateau_stop"], result["right_censored"]) == (status, stop, censored)


def test_support_loss_censors_before_survivor_curve_changes():
    result = describe(np.r_[np.ones(64), np.full(64, 0.1)], n=np.r_[np.full(64, 36), np.full(64, 30)], selected=36)
    assert result["plateau_stop"] == 64
    assert result["right_censored"] and result["support_changed"]
    assert result["exit_direction"] is None


def test_isolated_exit_and_pending_last_block_are_distinct():
    result = describe(np.r_[np.ones(16), np.full(8, 0.5), np.ones(104)])
    assert result["plateau_stop"] == 128 and result["isolated_outside_blocks"] == 1
    assert result["quality"] == "excursions"
    pending = describe(np.r_[np.ones(120), np.full(8, 0.5)])
    assert pending["plateau_stop"] == 120 and pending["pending_tail_blocks"] == 1
    assert pending["right_censored"]
    oscillating = describe(np.repeat(np.tile([1.0, 1.5], 8), 8))
    assert oscillating["status"] == "weak_irregular_prefix"


def test_configurable_width_persistence_and_startup():
    rule = PlateauRule(block_width=4, persistence=3, minimum_span=8)
    curve = np.r_[np.full(4, 2.0), np.ones(12), np.full(12, 0.5)]
    result = describe(curve, burnin=4, rule=rule)
    assert result["plateau_stop"] == 16 and result["observed_stable_span"] == 12
    pending = describe(curve[:-4], burnin=4, rule=rule)
    assert pending["right_censored"] and pending["pending_tail_blocks"] == 2
    assert pending["plateau_stop"] == 16
    assert window_quality(curve, 4, 16, 0.2, rule=rule)["clean_band"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"burnin": -1},
        {"tolerance": 0},
        {"tolerance": 1},
        {"n": [1.5] * 16, "selected": 2},
        {"n": [3] * 16, "selected": 2},
    ],
)
def test_invalid_rule_or_support_rejected(kwargs):
    with pytest.raises(ValueError):
        describe(np.ones(16), **kwargs)


def test_invalid_curve_is_not_silently_filtered():
    for curve in ([1, float("nan")], [1, -0.1], [[1, 1]]):
        with pytest.raises(ValueError):
            describe(curve)
