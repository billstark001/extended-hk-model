"""Frozen finite-account recommendation references, independent of mesoscopic cells.

These are candidate-law experiments, not a finite-N closure for rho/E evolution.
The final law uses the same exponential-race law as microscopic A-ES sampling;
its RNG stream and floating-point tie order are not a microscopic replay.
"""

import argparse
import json
from math import fsum, isfinite, log1p

VARIANTS = ("iid", "exclude_self", "exclude_followees", "without_replacement")
SCHEMA = "finite-account-candidates-v1"


def candidate_weights(opinions, receiver, *, tolerance, steepness=4.0, followees=(), variant="without_replacement"):
    """Use actual account identities; equal opinions do not merge candidates."""
    opinions = tuple(float(x) for x in opinions)
    if not opinions or any(not isfinite(x) or abs(x) > 1 for x in opinions):
        raise ValueError("finite opinions in [-1,1] required")
    if not isinstance(receiver, int) or not 0 <= receiver < len(opinions):
        raise ValueError("receiver must name an account")
    if variant not in VARIANTS or not isfinite(tolerance) or tolerance <= 0 or not isfinite(steepness) or steepness <= 0:
        raise ValueError("unknown candidate variant or invalid opinion score")
    followees = tuple(followees)
    if len(set(followees)) != len(followees) or receiver in followees or any(
        not isinstance(j, int) or not 0 <= j < len(opinions) for j in followees
    ):
        raise ValueError("followees must be distinct other account identities")
    excluded = {receiver} if variant != "iid" else set()
    if variant in ("exclude_followees", "without_replacement"):
        excluded.update(followees)
    return tuple(
        0.0 if j in excluded else max(1 - abs(opinions[j] - opinions[receiver]) / tolerance, 0.0) ** steepness
        for j in range(len(opinions))
    )


def sample_candidates(weights, count, rng, *, replacement=False):
    """Sample a list without rho fallback when the account pool is empty."""
    weights = tuple(float(w) for w in weights)
    if not isinstance(count, int) or count < 0 or any(not isfinite(w) or w < 0 for w in weights):
        raise ValueError("nonnegative finite weights and integer count required")
    positive = [(j, w) for j, w in enumerate(weights) if w > 0]
    if not positive or count == 0:
        return ()
    if replacement:
        return tuple(rng.choices([j for j, _ in positive], [w for _, w in positive], k=count))
    keys = [(log1p(-rng.random()) / w, j) for j, w in positive]
    return tuple(j for _, j in sorted(keys, reverse=True)[:count])


def enumerate_lists(weights, count, *, replacement=False, maximum_states=1_000_000):
    """Exact sequential weighted-list distribution for a deliberately small pool.

    Continuous exponential races give the same ordered law. A hard state budget
    prevents an accidental factorial enumeration of a research-size population.
    """
    weights = tuple(float(w) for w in weights)
    if not isinstance(count, int) or count < 0 or maximum_states < 1 or any(not isfinite(w) or w < 0 for w in weights):
        raise ValueError("invalid list enumeration")
    positive = tuple(j for j, w in enumerate(weights) if w > 0)
    length = count if replacement and positive else min(count, len(positive))
    leaves = 1
    for depth in range(length):
        leaves *= len(positive) if replacement else len(positive) - depth
        if leaves > maximum_states:
            raise ValueError("exact-list state budget exceeded; reduce the account pool/count")
    result = {}

    def visit(prefix, available, probability):
        if len(prefix) == length:
            result[prefix] = probability
            return
        total = fsum(weights[j] for j in available)
        for j in available:
            visit((*prefix, j), available if replacement else tuple(k for k in available if k != j), probability * weights[j] / total)

    visit((), positive, 1.0)
    return result


def list_moments(distribution, selected):
    """Expected count, variance and empty-list probability for a fixed account set."""
    selected = set(selected)
    if not distribution or abs(fsum(distribution.values()) - 1) > 1e-10:
        raise ValueError("a normalized list distribution is required")
    mean = fsum(sum(j in selected for j in items) * p for items, p in distribution.items())
    second = fsum(sum(j in selected for j in items) ** 2 * p for items, p in distribution.items())
    return {"mean": mean, "variance": max(0.0, second - mean * mean), "empty_list_probability": distribution.get((), 0.0)}


def audit():
    """No-data account-law gates, including the N500 single-center counterexample."""
    opinions = (0.0, *([-0.3] * 249), *([0.3] * 250))
    center = {}
    for variant in VARIANTS:
        weights = candidate_weights(opinions, 0, tolerance=0.4, followees=range(1, 16), variant=variant)
        p = weights[0] / fsum(weights)
        center[variant] = {"positive_candidates": sum(w > 0 for w in weights), "first_center_probability": p,
                           "expected_center_entries_for_10_iid_slots": 10 * p if variant != "without_replacement" else 0.0}
    small = {}
    x = (0.0, 0.0, -0.3, 0.3)
    for variant in VARIANTS:
        weights = candidate_weights(x, 0, tolerance=0.4, followees=(2,), variant=variant)
        lists = enumerate_lists(weights, 3, replacement=variant != "without_replacement")
        small[variant] = {"weights": weights, "list_count": len(lists), "actual_length": len(next(iter(lists))),
                          "center_count": list_moments(lists, (0, 1))}
    return {"schema": SCHEMA, "scope": "candidate-law oracle; no opinion/network evolution or production finite-N closure",
            "microscopic_contract": "noise=0, no history/reposts, all original current posts available; self/followee exclusion then A-ES accounts",
            "single_center_N500": center, "four_account_exact_lists": small}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    print(json.dumps(audit(), indent=2))


if __name__ == "__main__":
    main()
