"""Weighted product-limit survival and finite-horizon observation bounds.

The estimator never extrapolates a positive survivor tail beyond observed
follow-up. At tied times, failures occur in the risk set that still includes
observations censored at that time. Interpretation requires the caller's
independent-censoring assumption; the finite observed-cohort bounds do not.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from collections.abc import Iterable


@dataclass(frozen=True)
class SurvivalObservation:
    duration: float
    event: bool
    weight: float = 1.0


@dataclass(frozen=True)
class SurvivalPoint:
    time: float
    risk_weight: float
    event_weight: float
    censor_weight: float
    survival: float


@dataclass(frozen=True)
class RestrictedMean:
    tau: float
    value: float | None
    lower: float | None
    upper: float | None
    status: str
    support: float


@dataclass(frozen=True)
class SurvivalEstimate:
    observations: tuple[SurvivalObservation, ...]
    points: tuple[SurvivalPoint, ...]

    def restricted_mean(self, tau: float) -> RestrictedMean:
        """Estimate integral_0^tau S(t)dt only where follow-up supports it."""
        if isinstance(tau, bool) or not math.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be positive and finite")
        if not self.observations:
            return RestrictedMean(tau, None, None, None, "no_episodes", 0.0)
        total_weight = math.fsum(row.weight for row in self.observations)
        lower = math.fsum((row.weight / total_weight) * min(row.duration, tau)
                          for row in self.observations)
        upper = math.fsum((row.weight / total_weight) * (tau if not row.event and row.duration < tau
                                                       else min(row.duration, tau))
                         for row in self.observations)
        support = max(row.duration for row in self.observations)
        previous, survival, area = 0.0, 1.0, 0.0
        for point in self.points:
            if point.time > tau:
                break
            area += (point.time - previous) * survival
            previous, survival = point.time, point.survival
        supported = support >= tau or survival == 0.0
        if not supported:
            return RestrictedMean(tau, None, lower, upper, "insufficient_followup", support)
        area += (tau - previous) * survival
        return RestrictedMean(tau, area, lower, upper, "estimated", support)


def product_limit(observations: Iterable[SurvivalObservation]) -> SurvivalEstimate:
    """Construct a weighted Kaplan--Meier curve from validated observations."""
    rows = tuple(observations)
    grouped: dict[float, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for row in rows:
        if (isinstance(row.duration, bool) or not math.isfinite(row.duration) or row.duration < 0
                or type(row.event) is not bool or isinstance(row.weight, bool)
                or not math.isfinite(row.weight) or row.weight <= 0):
            raise ValueError("survival observations need nonnegative durations, bool events and positive finite weights")
        grouped[row.duration][0 if row.event else 1].append(row.weight)
    try:
        risk = math.fsum(row.weight for row in rows)
    except OverflowError as error:
        raise ValueError("total survival weight must be finite") from error
    if rows and not math.isfinite(risk):
        raise ValueError("total survival weight must be finite")
    grouped_totals = [(time, math.fsum(failures), math.fsum(censored))
                      for time, (failures, censored) in sorted(grouped.items())]
    # Reverse cumulative sums retain the late risk set even when its weight is
    # tiny relative to earlier failures. Subtracting from the initial total
    # can destroy those weights through cancellation.
    risks = [0.0] * len(grouped_totals)
    remaining = 0.0
    for index in range(len(grouped_totals)-1, -1, -1):
        _, failures, censored = grouped_totals[index]
        remaining = math.fsum((remaining, failures, censored))
        risks[index] = remaining
    survival = 1.0
    points = []
    for (time, failures, censored), risk in zip(grouped_totals, risks):
        if failures:
            survival *= max(0.0, 1.0 - failures / risk)
            if math.isclose(failures, risk, rel_tol=1e-12, abs_tol=0.0):
                survival = 0.0
        points.append(SurvivalPoint(float(time), risk, failures, censored, survival))
    return SurvivalEstimate(rows, tuple(points))
