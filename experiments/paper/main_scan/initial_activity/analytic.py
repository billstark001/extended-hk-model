"""Leading initial-step activity approximation for the EHK M9 comparison.

The initial graph is directed ER, with expected out-degree ``k_n``, independent
of opinions drawn uniformly on [-1, 1].  All initial posts are their author's
current opinion; no history is used.  StructureM9 is approximated by uniform
opinion exposure.  OpinionM9's ranked slots are point masses at the receiver's
opinion, while its exploration slots remain uniform.

This is an analytical baseline, not an emulator of the Go recommendation code.
It replaces the ER degree by a Poisson law for eligibility, and replaces random
concordant counts by their means for opinion motion.  A conditional normal
approximation retains finite-list fluctuation in the absolute displacement.
The real ranked-list width, recommendation noise, duplicate exposure, and count
fluctuations are omitted.  In particular, no independent per-slot noise term is
added to the opinion approximation.

Only the Python standard library is required.  ``initial_activity`` accepts a
scalar or a one-dimensional iterable, returning scalar or list-valued metrics.
``global_estimates`` averages over the full uniform opinion distribution;
``bin_estimates`` averages within each initial-opinion bin, rather than merely
evaluating the curves at bin centres.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from numbers import Real
from typing import Iterable

METRICS = ("h", "m", "R", "V")


@dataclass(frozen=True)
class Parameters:
    """Parameters of the analytical initial-state baseline.

    ``n`` is recorded for comparison with the finite Go system; the leading
    formulas themselves use only expected degree, not a finite-N correction.
    ``exploration_fraction`` is Mix.RecSys1Rate, whose default is 0.1 for M9.
    """

    epsilon: float = 0.45
    k_n: float = 15.0
    k_r: int = 10
    alpha: float = 0.05
    q: float = 0.05
    n: int = 500
    exploration_fraction: float = 0.1

    def __post_init__(self) -> None:
        if not math.isfinite(self.epsilon) or not 0 < self.epsilon <= 2:
            raise ValueError("epsilon must lie in (0, 2]")
        if not isinstance(self.n, int) or self.n < 2:
            raise ValueError("n must be an integer at least 2")
        if not math.isfinite(self.k_n) or not 0 <= self.k_n <= self.n - 1:
            raise ValueError("k_n must lie in [0, n-1]")
        if not isinstance(self.k_r, int) or self.k_r < 0:
            raise ValueError("k_r must be a nonnegative integer")
        for name in ("alpha", "q", "exploration_fraction"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")


def _parameters(parameters: Parameters | None, overrides: dict) -> Parameters:
    return replace(parameters, **overrides) if parameters else Parameters(**overrides)


def m9_slot_counts(k_r: int = 10, exploration_fraction: float = 0.1) -> tuple[int, int]:
    """Return (ranked, exploration), following Go's int(k_r*fraction + .5).

    This deliberately does not use Python's round-to-even rule.  In the native
    Mix implementation the random component is RecSys1, so it is the random
    count that is rounded, then the ranked count receives the remainder.
    """

    if not isinstance(k_r, int) or k_r < 0:
        raise ValueError("k_r must be a nonnegative integer")
    if not math.isfinite(exploration_fraction) or not 0 <= exploration_fraction <= 1:
        raise ValueError("exploration_fraction must lie in [0, 1]")
    exploration = int(k_r * exploration_fraction + 0.5)
    return k_r - exploration, exploration


def folded_normal_mean(mu: float, variance: float) -> float:
    "Return E|Normal(mu, variance)|, including the zero-variance limit."

    if variance < 0:
        raise ValueError("variance must be nonnegative")
    if variance == 0:
        return abs(mu)
    sd = math.sqrt(variance)
    z = abs(mu) / sd
    return sd * math.sqrt(2 / math.pi) * math.exp(-0.5 * z * z) + abs(mu) * math.erf(z / math.sqrt(2))


def _family(policy: str) -> str:
    normalized = policy.lower()
    if normalized in ("structurem9", "structure", "s", "random"):
        return "structure"
    if normalized in ("opinionm9", "opinion", "o"):
        return "opinion"
    raise ValueError(f"unsupported analytical policy: {policy!r}")


def _one(x: float, family: str, p: Parameters) -> dict[str, float]:
    if not math.isfinite(x) or not -1 <= x <= 1:
        raise ValueError("initial opinions must lie in [-1, 1]")
    lo, hi = max(-1.0, x - p.epsilon), min(1.0, x + p.epsilon)
    c = (hi - lo) / 2  # Concordance probability of a uniform random post.
    b = (hi + lo) / 2 - x  # Accepted uniform-post mean, relative to receiver.
    var = c * c / 3  # Variance of a uniform opinion on the truncated interval.
    has_discordant_neighbor = -math.expm1(-p.k_n * (1 - c))

    ranked, exploration = m9_slot_counts(p.k_r, p.exploration_fraction)
    if family == "structure" or ranked == 0:
        h = has_discordant_neighbor * (1 - (1 - c) ** p.k_r)
        count = (p.k_n + p.k_r) * c
        m = folded_normal_mean(b, var / count) if count > 0 else 0.0
    else:
        # Positive ranked count supplies concordant targets in the point-mass
        # approximation.  These slots contribute zero displacement numerator.
        h = has_discordant_neighbor
        random_count = (p.k_n + exploration) * c
        denominator = ranked + random_count
        m = folded_normal_mean(random_count * b / denominator, random_count * var / denominator**2)
    return {"h": h, "m": m, "R": p.q * h, "V": p.alpha * m}


def initial_activity(
    x: float | Iterable[float], policy: str, parameters: Parameters | None = None, **overrides
) -> dict[str, float] | dict[str, list[float]]:
    """Estimate h(x), m(x), R(0|x), V(0|x) for one or many initial opinions.

    h is a pre-q eligibility coefficient. m is an expected absolute unscaled
    HK displacement. R and V are per-agent, per-native-round activity rates.
    """

    p = _parameters(parameters, overrides)
    family = _family(policy)
    if isinstance(x, Real):
        return _one(float(x), family, p)
    values = [_one(float(item), family, p) for item in x]
    return {key: [row[key] for row in values] for key in METRICS}


def _interval_estimates(lo: float, hi: float, family: str, p: Parameters, intervals: int) -> dict[str, float]:
    "Composite Simpson averages, splitting at confidence-boundary kinks."

    if intervals < 2:
        raise ValueError("integration intervals must be at least 2")
    if not -1 <= lo < hi <= 1:
        raise ValueError("integration interval must lie in [-1, 1]")
    knots = sorted({lo, hi, *[z for z in (-1 + p.epsilon, 1 - p.epsilon) if lo < z < hi]})
    integrals = dict.fromkeys(MR := ("h", "m"), 0.0)
    for left, right in zip(knots, knots[1:]):
        steps = max(2, math.ceil(intervals * (right - left) / (hi - lo)))
        steps += steps % 2
        dx = (right - left) / steps
        totals = {key: _one(left, family, p)[key] + _one(right, family, p)[key] for key in MR}
        for j in range(1, steps):
            row = _one(left + j * dx, family, p)
            weight = 4 if j % 2 else 2
            for key in MR:
                totals[key] += weight * row[key]
        for key in MR:
            integrals[key] += totals[key] * dx / 3
    h, m = (integrals[key] / (hi - lo) for key in MR)
    return {"h": h, "m": m, "R": p.q * h, "V": p.alpha * m}


def global_estimates(
    policy: str, parameters: Parameters | None = None, *, intervals: int = 4000, **overrides
) -> dict[str, float]:
    "Average the analytical baseline over x ~ Uniform[-1, 1]."

    p = _parameters(parameters, overrides)
    return _interval_estimates(-1.0, 1.0, _family(policy), p, intervals)


def bin_estimates(
    edges: Iterable[float],
    policy: str,
    parameters: Parameters | None = None,
    *,
    intervals_per_bin: int = 200,
    **overrides,
) -> dict[str, list[float]]:
    "Average within uniform initial-opinion bins for matched Go comparisons."

    p = _parameters(parameters, overrides)
    family = _family(policy)
    bounds = [float(x) for x in edges]
    if len(bounds) < 2 or any(not -1 <= x <= 1 for x in bounds):
        raise ValueError("at least two finite bin edges in [-1, 1] are required")
    if any(right <= left for left, right in zip(bounds, bounds[1:])):
        raise ValueError("bin edges must be strictly increasing")
    rows = [_interval_estimates(left, right, family, p, intervals_per_bin) for left, right in zip(bounds, bounds[1:])]
    return {
        "centers": [(left + right) / 2 for left, right in zip(bounds, bounds[1:])],
        **{key: [row[key] for row in rows] for key in METRICS},
    }


def approximation_metadata(parameters: Parameters | None = None, **overrides) -> dict:
    "Machine-readable scope and omissions, suitable for an artifact manifest."

    p = _parameters(parameters, overrides)
    ranked, exploration = m9_slot_counts(p.k_r, p.exploration_fraction)
    return {
        "id": "er-uniform-point-ranked-mean-count-folded-normal-v1",
        "parameters": asdict(p),
        "slots": {"ranked": ranked, "exploration": exploration},
        "initial_opinions": "independent Uniform[-1,1], independent of directed ER graph",
        "initial_posts": "each author carries its own current opinion; no retained history",
        "eligibility": "Poisson expected-degree approximation; independent uniform exposure for StructureM9",
        "opinion_motion": "mean concordant counts and conditional normal list-average displacement",
        "ranked_opinion_law": "point mass at receiver opinion, with zero ranked displacement numerator",
        "integration": "uniform initial-opinion average; complete confidence-boundary correction",
        "units": {
            "h": "pre-q completion-eligibility coefficient",
            "m": "absolute unscaled opinion displacement",
            "R": "completed replacements per agent-round",
            "V": "absolute opinion displacement per agent-round",
        },
        "omissions": [
            "finite-N rank width and actual recommendation-noise response",
            "duplicate exposure and candidate-availability dependence",
            "random concordant-count and random-denominator effects on m",
            "non-normal finite-list average displacement",
        ],
        "validity": "m is a leading approximation, especially when expected concordant counts are not small; it is not clipped or fitted to Go measurements",
        "slot_source": "social-media-models/recsys/mix.go: RecommendWithLayout; Random is RecSys1 in simulation/scenario-metadata.go",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epsilon", type=float, default=0.45)
    parser.add_argument("--k-n", type=float, default=15.0)
    parser.add_argument("--k-r", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--q", type=float, default=0.05)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--exploration-fraction", type=float, default=0.1)
    parser.add_argument("--x", type=float, nargs="+")
    args = parser.parse_args()
    p = Parameters(**{key: value for key, value in vars(args).items() if key != "x"})
    values = {
        policy: initial_activity(args.x, policy, p) if args.x is not None else global_estimates(policy, p)
        for policy in ("StructureM9", "OpinionM9")
    }
    print(json.dumps({"metadata": approximation_metadata(p), "estimates": values}, indent=2))


if __name__ == "__main__":
    main()
