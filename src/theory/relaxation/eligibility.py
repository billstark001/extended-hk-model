"""Evaluate rewiring eligibility on the observed pre-update microscopic states."""

import numpy as np

from ..energy import interaction_matrix
from ..exposure import at_least_one
from ..parameters import Parameters
from ..recommendation import recommendation_kernel
from ..state import PairState, opinion_grid


def validated_observations(p, obs, *, executed=None, detail_steps=None):
    """Cross-check counts and losses on the entire run and on the cell-resolved prefix."""
    n, k = p.population, p.degree

    def read(key, width=1):
        column = np.asarray(obs.get(key), float)
        steps = detail_steps if key.startswith("cell_") else executed
        if (
            column.ndim != 1
            or not column.size
            or column.size % width
            or (steps is not None and column.size != steps * width)
            or not np.isfinite(column).all()
            or (column < 0).any()
        ):
            raise ValueError(f"invalid observation {key}")
        if not key.endswith("expected") and ((column > n * k**2).any() or (column != np.floor(column)).any()):
            raise ValueError(f"invalid count {key}")
        return column.reshape(-1, width)

    hist = read("j_histogram", k + 1)
    counts = read("cell_count", p.bins)
    detail = len(counts)
    if detail > len(hist) or (hist.sum(1) != n).any() or (counts.sum(1) != n).any():
        raise ValueError("histogram and cell rows must account for the entire population")

    def events(prefix, size):
        fields = ("positive_j", "positive_v", "eligible", "list_expected")
        rows = {name: read(prefix + name, size.shape[1]) for name in fields}
        if any(value.shape != size.shape for value in rows.values()):
            raise ValueError("inconsistent list observation lengths")
        j, v, both, loss = rows.values()
        if ((j > size) | (v > size) | (both > np.minimum(j, v)) | (both < j + v - size)).any():
            raise ValueError("inconsistent eligibility and nonempty list counts")
        maximum = (p.dt * p.q * p.epsilon**2 / (2 * n * k)) * both
        if (loss > maximum + 1e-13).any():
            raise ValueError("list expectation exceeds eligible loss bound")
        return rows

    totals = events("", np.full((len(hist), 1), n))
    if (hist[:, 0] + totals["positive_j"][:, 0] != n).any():
        raise ValueError("J histogram disagrees with positive counts")
    cells = events("cell_", counts)
    for key, values in cells.items():
        if not np.allclose(values.sum(1), totals[key][:detail, 0], rtol=0, atol=1e-13):
            raise ValueError(f"cell and global {key} disagree")

    positive = cells["positive_j"]
    first, second = (read(name, p.bins) for name in ("cell_sum_j", "cell_sum_j2"))
    levels = np.arange(k + 1)
    for power, observed in enumerate((first, second), start=1):
        if observed.shape != counts.shape or (observed.sum(1) != hist[:detail] @ (levels**power)).any():
            raise ValueError("cell moments disagree with J histogram")
    # On the positive subset 1 <= J <= k. The second moment is bounded
    # below by Cauchy-Schwarz and above by the chord through 1 and k.
    if (
        (first < positive)
        | (first > k * positive)
        | (second * positive < first**2)
        | (second > (k + 1) * first - k * positive)
        | ((second - first) % 2 != 0)
    ).any():
        raise ValueError("infeasible within-cell discordant counts")
    return counts, first, positive, {key: value[:detail, 0] for key, value in totals.items()}


def _conditional_targets(p, counts):
    """Probability of a compatible recommendation and conditional energy drop."""
    if p.recommender not in ("random", "opinion_random"):
        raise ValueError("structural recommendation needs a target-pair measure")
    axis = opinion_grid(p.bins)
    # Both kernels reweight the empirical population, including the receiver.
    # Their relative scores are independent of the population. Compute those
    # scores once on a uniform reference, then renormalize at every step.
    reference = PairState.random_mixing(np.full(p.bins, 1 / p.bins), p.degree)
    scores = recommendation_kernel(
        reference, axis, kind=p.recommender, steepness=p.steepness, tolerance=p.opinion_tolerance
    )
    # Use integer offsets to include every cell exactly at the confidence radius.
    index = np.arange(p.bins)
    compatible = scores * (2 * np.abs(index[:, None] - index) / p.bins <= p.epsilon)
    total = counts @ scores.T
    mass = counts @ compatible.T
    gain = counts @ (compatible * (p.epsilon**2 / 2 - interaction_matrix(axis, p.epsilon))).T
    probability = np.divide(mass, total, out=np.zeros_like(mass), where=total > 0)
    drop = np.divide(gain, mass, out=np.zeros_like(gain), where=mass > 0)
    return np.clip(probability, 0, 1), drop


def same_state(p, obs) -> dict[str, np.ndarray]:
    """One value per detailed opportunity. Eligibility is measured before acceptance.

    J and V count actual discordant followees and concordant recommendations.
    J is classified before grouping receivers into cells. Predicted eligibility
    uses the empirical cell mean of J and a bin-center candidate law. Expected
    losses include acceptance and are normalized per directed edge.
    """
    params = Parameters(**p)
    params.validate()
    n, k, q_step = params.population, params.degree, params.dt * params.q
    counts, first, positive, actual = validated_observations(params, obs)
    mean_j = np.divide(first, counts, out=np.zeros_like(first), where=counts > 0)
    probability, drop = _conditional_targets(params, counts)
    h_n = at_least_one(mean_j / k, k)
    h_r = at_least_one(probability, params.recommendations)
    # In receiver counts the two caps constrain h and q_step*h, respectively.
    # At zero acceptance the stock cap uses the right limit for nonempty stock.
    receiver = np.minimum(first, counts)
    stock = np.minimum(first / q_step, counts) if q_step else counts * (first > 0)
    estimates = {
        "finite": counts * h_n * h_r,
        "nonzero": positive * h_r,
        "receiver": receiver * (probability > 0),
        "edge_stock": stock * (probability > 0),
    }
    result = {
        "actual": actual["eligible"] / n,
        "positive_j": actual["positive_j"] / n,
        "positive_v": actual["positive_v"] / n,
        "list_expected": actual["list_expected"],
        "hN": (counts * h_n).sum(1) / n,
        "hR": (counts * h_r).sum(1) / n,
        "discordance": first.sum(1) / (n * k),
    }
    for key, receivers in estimates.items():
        result[key] = receivers.sum(1) / n
        result[key + "_expected"] = (receivers * drop).sum(1) * (q_step / (n * k))
    # The concavity bound remains reconstructible from the mean exposure alone.
    # Average first, then clip only for display. The direct receiver bound is tighter.
    result["conservative_bound"] = result["hN"] / at_least_one(1 / k, k)
    return result
