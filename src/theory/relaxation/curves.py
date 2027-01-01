"""Align real observations for matched comparisons without extending raw records.

Rows are node energy, edge energy and the signed cumulative change in edge
energy due to replacement at frozen opinions. The last row starts at zero.
"""

import numpy as np
from scipy.integrate import cumulative_trapezoid  # type: ignore[import-untyped]

from ..release import checked_curve, release_clock
from ..scaling import energy_curve_comparison


def analysis_grid(horizon, step=0.02, interval=0.1):
    """Preserve the initial update, regular analysis cadence and exact endpoint."""
    if not np.isfinite([horizon, step, interval]).all() or min(horizon, step, interval) <= 0:
        raise ValueError("horizon, step and interval must be finite and positive")
    last, stride = round(horizon / step), round(interval / step)
    if min(last, stride) < 1 or not np.allclose([last * step, stride * step], [horizon, interval], rtol=0, atol=1e-10):
        raise ValueError("horizon and interval must be whole numbers of updates")
    times = np.unique(np.r_[0, 1, np.arange(stride, last, stride), last]) * step
    times[-1] = horizon
    return times


def align(tau, observed_tau, node, edge, budget_rewire, *, stopped=False):
    """Select the analysis samples, holding a confirmed early stop at the actual terminal value.

    Interior gaps are errors. The caller must verify the stop reason before
    allowing an extension. A short administrative window has no such tail.
    """
    tau, _ = checked_curve(tau, tau)
    times, node = checked_curve(observed_tau, node)
    _, edge = checked_curve(times, edge)
    _, budget = checked_curve(times, budget_rewire)
    if budget[0] != 0:
        raise ValueError("the cumulative rewiring budget must start at zero")
    held = tau > times[-1] + 1e-10
    if held.any() and not stopped:
        raise ValueError("incomplete observations require a confirmed stop for last-value extension")
    index = np.minimum(np.searchsorted(times, tau - 1e-10), len(times) - 1)
    if not np.allclose(times[index[~held]], tau[~held], atol=1e-10, rtol=0):
        raise ValueError("missing interior analysis samples")
    return np.stack((node[index], edge[index], budget[index]))


def _ensemble(tau, curves, weights=None):
    """Validate a conditional ensemble and whole-process resampling weights."""
    tau, _ = checked_curve(tau, tau)
    paths = np.asarray(curves, float)
    if paths.ndim == 2:
        paths = paths[None, ...]
    if paths.ndim != 3 or not len(paths) or paths.shape[1:] != (3, len(tau)) or not np.isfinite(paths).all():
        raise ValueError("expected finite node, edge and cumulative rewiring histories on the same grid")
    if np.any(paths[:, 2, 0] != 0):
        raise ValueError("the cumulative rewiring budget must start at zero")
    w = np.full(len(paths), 1 / len(paths)) if weights is None else np.asarray(weights, float)
    if (
        w.ndim not in (1, 2)
        or not len(w)
        or w.shape[-1] != len(paths)
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or not np.allclose(w.sum(axis=-1), 1, atol=1e-12, rtol=1e-12)
    ):
        raise ValueError("weights must be nonnegative process probabilities summing to one")
    return tau, paths, w


def cumulative_area(tau, curves):
    """Cumulative normalized node and edge areas of the conditional mean, including rebounds."""
    tau, paths, weights = _ensemble(tau, curves)
    mean = weights @ paths[:, :2].reshape(len(paths), -1)
    clocks = [release_clock(tau, row) for row in mean.reshape(2, -1)]
    areas = cumulative_trapezoid([clock.survival for clock in clocks], tau, initial=0)
    for i, clock in enumerate(clocks):
        if not np.isfinite(clock.area):
            areas[i] = np.nan
    return areas


def forward_errors(tau, reference, prediction, *, weights=None):
    """Return forward discrepancies and signed error curves in percent of initial micro energy.

    Both inputs must already cover the same observed short window. Positive
    cumulative loss equals minus the cumulative rewiring budget. Loss and
    residual edge energy share the initial edge-energy denominator. Each
    bootstrap draw recomputes the raw conditional mean before taking gaps.
    """
    tau, paths, w = _ensemble(tau, reference, weights)
    _, model, _ = _ensemble(tau, prediction)
    if len(model) != 1:
        raise ValueError("expected a single deterministic prediction")
    stats, signed = {}, {}
    for i, name in enumerate(("rho", "edge", "loss")):
        sign = -1 if name == "loss" else 1
        actual, predicted = sign * (w @ paths[:, i]), sign * model[0, i]
        scale = w @ paths[:, 0 if i == 0 else 1, 0]
        factor = np.divide(100.0, scale, where=scale > 0, out=np.full_like(scale, np.nan))
        signed[name] = (predicted - actual) * factor[..., None]
        # Use the raw integral, including intersections inside a sample interval.
        # Cumulative loss starts at zero so its own initial level cannot normalize it.
        areas = [
            energy_curve_comparison(tau, row, tau, predicted, horizon=tau[-1])["integrated_absolute_gap"]
            for row in np.atleast_2d(actual)
        ]
        stats[name + "_D"] = np.asarray(areas).reshape(factor.shape) * factor / tau[-1]
        stats[name + "_bias"] = np.trapezoid(signed[name], x=tau) / tau[-1]
    return stats, signed
