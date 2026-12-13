"""Curve comparison for tau=alpha*t, r=q/alpha, without endpoint alignment."""

import numpy as np
from scipy.integrate import trapezoid

from .release import checked_curve, release_clock


def energy_curve_comparison(reference_time, reference, time, values, *, horizon: float | None = None,
                            window_policy="common_observed") -> dict[str, float | str]:
    """Integrate the absolute raw-energy gap under an explicit window policy.

    Both curves are piecewise linear on their recorded grids. Zero crossings
    of their difference are included before integration, so crossings do not
    inflate the L1 area. The normalized result is a fraction of
    ``horizon * reference[0]``; no percentage factor or tail estimate is used.
    ``common_observed`` requires an explicit horizon covered by both curves.
    ``pair_max_last_value`` uses the later observed endpoint and holds the
    shorter curve at its last value; held durations are reported separately
    from actual time coverage. This policy forbids an explicit horizon.
    """
    if window_policy not in ("common_observed", "pair_max_last_value"):
        raise ValueError("unknown energy comparison window policy")
    if window_policy == "pair_max_last_value":
        if horizon is not None:
            raise ValueError("pair_max_last_value selects its horizon from recorded endpoints")
    else:
        if horizon is None or isinstance(horizon, (bool, np.bool_)):
            raise ValueError("comparison horizon must be finite and positive")
        try:
            horizon = float(horizon)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("comparison horizon must be finite and positive") from error
        if not np.isfinite(horizon) or horizon <= 0:
            raise ValueError("comparison horizon must be finite and positive")
    reference_time, reference = checked_curve(reference_time, reference)
    time, values = checked_curve(time, values)
    if window_policy == "pair_max_last_value":
        horizon = float(max(reference_time[-1], time[-1]))
    assert horizon is not None
    initial = float(reference[0])
    reference_held = max(0., horizon - float(reference_time[-1])) if window_policy == "pair_max_last_value" else 0.
    held = max(0., horizon - float(time[-1])) if window_policy == "pair_max_last_value" else 0.
    result: dict[str, float | str] = {
        "integrated_absolute_gap": np.nan,
        "relative_mean_absolute_gap": np.nan,
        "terminal_absolute_gap": np.nan,
        "maximum_absolute_gap": np.nan,
        "reference_initial_energy": initial,
        "comparison_horizon_tau": horizon,
        "reference_observed_horizon_tau": float(reference_time[-1]),
        "observed_horizon_tau": float(time[-1]),
        "window_policy": window_policy,
        "reference_held_duration_tau": reference_held,
        "held_duration_tau": held,
        "coverage_status": "insufficient_time_coverage",
        "observed_coverage_status": "insufficient_time_coverage",
        "normalization_status": "valid" if initial > 0 else "nonpositive_reference_initial_energy",
    }
    if window_policy == "common_observed" and (horizon > reference_time[-1] or horizon > time[-1]):
        return result
    grid = np.unique(np.r_[0., reference_time[(reference_time > 0) & (reference_time < horizon)],
                           time[(time > 0) & (time < horizon)], horizon])
    with np.errstate(over="ignore", invalid="ignore"):
        difference = np.interp(grid, time, values) - np.interp(grid, reference_time, reference)
    if not np.isfinite(difference).all():
        raise ValueError("energy difference must be finite")
    crossing = ((difference[:-1] < 0) & (difference[1:] > 0)
                | (difference[:-1] > 0) & (difference[1:] < 0))
    # Interpolate the difference itself: its segments are linear on the union
    # of both grids, and the inserted roots are exact zeros of those segments.
    if crossing.any():
        left, right = np.abs(difference[:-1][crossing]), np.abs(difference[1:][crossing])
        scale = np.maximum(left, right)
        left, right = left / scale, right / scale
        weight = left / (left + right)
        roots = grid[:-1][crossing] + np.diff(grid)[crossing] * weight
        absolute_grid = np.r_[grid, roots]
        absolute_values = np.r_[np.abs(difference), np.zeros(len(roots))]
        order = np.argsort(absolute_grid)
        absolute_grid, absolute_values = absolute_grid[order], absolute_values[order]
    else:
        absolute_grid, absolute_values = grid, np.abs(difference)
    with np.errstate(over="ignore", invalid="ignore"):
        integral = float(trapezoid(absolute_values, absolute_grid))
    if not np.isfinite(integral):
        raise ValueError("integrated energy gap must be finite")
    result.update(integrated_absolute_gap=integral, terminal_absolute_gap=float(abs(difference[-1])),
                  maximum_absolute_gap=float(np.max(np.abs(difference))), coverage_status="complete",
                  observed_coverage_status="last_value_extended" if reference_held or held else "complete")
    if initial > 0:
        with np.errstate(over="ignore", invalid="ignore"):
            normalized = float(np.divide(integral / horizon, initial))
        if np.isfinite(normalized):
            result["relative_mean_absolute_gap"] = normalized
        else:
            result["normalization_status"] = "nonfinite_normalized_gap"
    return result


def residual_area_comparison(reference_time, reference, time, values) -> dict[str, float]:
    """Compare normalized residual areas through each curve's observed endpoint.

    Each release clock estimates its own terminal plateau with the established
    tail-median protocol. Neither endpoint is aligned, truncated to the other
    curve nor extrapolated. Undefined or nonpositive reference areas have no
    relative change; malformed input curves retain ``release_clock`` validation.
    """
    reference_area = release_clock(reference_time, reference).area
    area = release_clock(time, values).area
    change = np.nan
    if np.isfinite(reference_area) and reference_area > 0 and np.isfinite(area):
        with np.errstate(over="ignore", invalid="ignore"):
            relative = abs(float(np.divide(area, reference_area)) - 1)
        if np.isfinite(relative):
            change = float(relative)
    return {"reference_mean_tau": float(reference_area), "mean_tau": float(area),
            "mean_relative_change": change}


def curve_distance(reference_time, reference, time, values) -> dict[str, float]:
    """Compare curves on the union grid up to their common horizon.

    Both times must start at zero and use the same units. Return maximum and RMS
    gaps scaled by the reference range or initial magnitude, without endpoint
    normalization or rescaling either clock.
    """
    t0, y0 = checked_curve(reference_time, reference)
    t1, y1 = checked_curve(time, values)
    horizon = min(t0[-1], t1[-1])
    grid = np.unique(np.r_[t0[t0 <= horizon], t1[t1 <= horizon], horizon])
    a, b = np.interp(grid, t0, y0), np.interp(grid, t1, y1)
    scale = max(float(np.ptp(a)), abs(float(a[0])), 1e-15)
    delta = a - b
    return {
        "horizon": float(horizon),
        "absolute_max": float(np.max(abs(delta))),
        "relative_max": float(np.max(abs(delta)) / scale),
        "relative_rms": float(np.sqrt(trapezoid(delta**2, grid) / horizon) / scale),
    }
