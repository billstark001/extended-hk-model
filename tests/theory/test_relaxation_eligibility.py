"""Same-state eligibility on hand-counted pre-commit lists."""

import numpy as np
import pytest

from theory.parameters import Parameters
from theory.relaxation.eligibility import same_state


def _example():
    p = Parameters(alpha=0.5, ratio=1, degree=2, recommendations=2, bins=5, population=8).to_dict()
    # At the first step one of the leftmost three receivers has J=1.
    # One of the four rightmost has J=2, but has no compatible target.
    # The second population is concentrated in a single cell. Only global
    # observations are available for the third opportunity.
    loss = 0.5 * (0.4**2 / 2) / (8 * 2)
    obs = {
        "eligible": [1, 0, 3],
        "positive_j": [2, 0, 4],
        "positive_v": [5, 8, 7],
        "list_expected": [loss, 0, 2 * loss],
        "j_histogram": [6, 1, 1, 8, 0, 0, 4, 4, 0],
        "cell_count": [3, 1, 0, 0, 4, 0, 0, 8, 0, 0],
        "cell_sum_j": [1, 0, 0, 0, 2] + [0] * 5,
        "cell_sum_j2": [1, 0, 0, 0, 4] + [0] * 5,
        "cell_positive_j": [1, 0, 0, 0, 1] + [0] * 5,
        "cell_positive_v": [2, 1, 0, 0, 2, 0, 0, 8, 0, 0],
        "cell_eligible": [1] + [0] * 9,
        "cell_list_expected": [loss] + [0] * 9,
    }
    return p, obs


def test_condition_on_receivers_before_averaging_over_population():
    p, obs = _example()
    row = same_state(p, obs)
    assert all(v.shape == (2,) for v in row.values())
    left, right = 1 - (1 - 1 / 6) ** 2, 1 - (1 - 2 / 8) ** 2
    h_n = (3 * left + 4 * right) / 8
    # Exactly half of the candidate mass is compatible in every occupied
    # cell, including the candidates at exactly epsilon from the source.
    h_r = 1 - (1 - 0.5) ** 2
    expected = {
        "actual": 1 / 8,
        "positive_j": 2 / 8,
        "hN": h_n,
        "conservative_bound": h_n / 0.75,
        "finite": h_n * h_r,
        "nonzero": 2 / 8 * h_r,
        "receiver": 3 / 8,
        "edge_stock": 6 / 8,
        "discordance": 3 / 16,
        "list_expected": obs["list_expected"][0],
        "finite_expected": 0.5 / 16 * h_r * (3 * left * 0.08 * 3 / 4 + 4 * right * 0.08),
        "receiver_expected": 0.5 / 16 * (0.08 * 3 / 4 + 2 * 0.08),
        "edge_stock_expected": 0.5 / 16 * (2 * 0.08 * 3 / 4 + 4 * 0.08),
    }
    for key, value in expected.items():
        np.testing.assert_allclose(row[key], [value, 0], atol=1e-15)
    np.testing.assert_allclose(row["positive_v"], [5 / 8, 1])
    np.testing.assert_allclose(row["hR"], [h_r, 1])
    # Identical per-opportunity acceptance under another physical clock.
    adjusted = same_state(dict(p, dt=0.5, ratio=2), obs)
    for key in row:
        np.testing.assert_allclose(adjusted[key], row[key])


def test_opinion_candidates_use_their_conditional_gain_law():
    p, obs = _example()
    p.update(recommender="opinion_random", steepness=4, epsilon=0.5, opinion_tolerance=0.5)
    row = same_state(p, obs)
    np.testing.assert_allclose(row["finite"], row["hN"])
    np.testing.assert_allclose(row["nonzero"], row["positive_j"])
    score = (1 - 0.4 / 0.5) ** 4
    gain = (3 * 0.125 + score * (0.125 - 0.4**2 / 2)) / (3 + score)
    assert row["receiver_expected"][0] == pytest.approx(0.5 / 16 * (gain + 2 * 0.125))
    with pytest.raises(ValueError, match="target-pair"):
        same_state(dict(p, recommender="structure_random_l0"), obs)


def test_zero_acceptance_keeps_the_pre_acceptance_fractions():
    p, obs = _example()
    obs["list_expected"] = [0] * 3
    obs["cell_list_expected"] = [0] * 10
    with np.errstate(divide="raise", invalid="raise"):
        row = same_state(dict(p, ratio=0), obs)
    np.testing.assert_allclose(row["edge_stock"], [7 / 8, 0])
    np.testing.assert_allclose(row["receiver"], [3 / 8, 0])
    assert row["finite"][0] > 0
    for key, value in row.items():
        if key.endswith("_expected"):
            assert not value.any()


@pytest.mark.parametrize(
    "column,index,value",
    [
        ("j_histogram", 8, 1),  # final step after the cell-resolved prefix
        ("j_histogram", 0, 5.5),
        ("positive_j", 2, 3),  # histogram zero bin disagrees with event count
        ("eligible", 2, 2),  # impossible intersection of J>0 and V>0
        ("positive_v", 1, 9),
        ("cell_count", 0, 2),
        ("cell_sum_j", 0, 2),
        ("cell_sum_j2", 4, 2),
        ("cell_positive_j", 4, 0),
        ("cell_positive_v", 0, 3),
        ("cell_eligible", 4, 1),
        ("cell_list_expected", 0, 0),
        ("list_expected", 2, 1),
        ("list_expected", 1, np.nan),
    ],
)
def test_reject_inconsistent_counts_and_losses(column, index, value):
    p, obs = _example()
    obs[column][index] = value
    with pytest.raises(ValueError):
        same_state(p, obs)


def test_reject_impossible_cell_moments_even_when_global_moments_match():
    p, obs = _example()
    obs["cell_sum_j2"][:5] = [4, 0, 0, 0, 1]
    with pytest.raises(ValueError, match="within-cell"):
        same_state(p, obs)
