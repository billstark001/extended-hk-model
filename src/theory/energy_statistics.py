"""Conditional energy-trajectory discrepancies and process-bootstrap intervals."""

from typing import Any

import numpy as np

from .release import checked_curve
from .scaling import energy_curve_comparison


def conditional_energy_gap_statistics(
    reference_time,
    reference_trajectories,
    prediction_time,
    prediction,
    weights,
    *,
    confidence=.95,
    window_policy="pair_max_last_value",
    horizon=None,
):
    """Compare a conditional microscopic mean with a deterministic prediction.

    Each bootstrap row first resamples complete microscopic trajectories into a
    new mean curve. The energy-gap functional is then evaluated on that mean,
    including its own initial reference energy. This estimates discrepancy of
    the conditional mean, rather than the average discrepancy of random paths.
    All normalized values remain fractions; percentage conversion belongs to
    presentation. A single observed process has no estimated process interval.
    """
    references, weights = np.asarray(reference_trajectories, float), np.asarray(weights, float)
    if references.ndim != 2 or not len(references):
        raise ValueError("a nonempty process-by-time reference matrix is required")
    reference_time, _ = checked_curve(reference_time, references[0])
    if not np.isfinite(references).all():
        raise ValueError("reference process energies must be finite")
    if (weights.ndim != 2 or not len(weights) or weights.shape[1] != len(references)
            or not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.allclose(weights.sum(axis=1), 1, rtol=1e-12, atol=1e-12)):
        raise ValueError("bootstrap weights must be finite nonnegative process weights summing to one")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one")
    point = energy_curve_comparison(reference_time, references.mean(axis=0), prediction_time, prediction,
                                    horizon=horizon, window_policy=window_policy)
    samples = np.empty(len(weights), dtype=float)
    # Bound temporary mean-curve storage even for long recorded trajectories.
    for start in range(0, len(weights), 128):
        means = weights[start:start + 128] @ references
        for offset, mean in enumerate(means):
            comparison = energy_curve_comparison(reference_time, mean, prediction_time, prediction,
                                                 horizon=horizon, window_policy=window_policy)
            samples[start + offset] = float(comparison["relative_mean_absolute_gap"])
    finite = samples[np.isfinite(samples)]
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(finite, [tail, 1 - tail]) if len(finite) else (np.nan, np.nan)
    summary: dict[str, Any] = {
        **point,
        "lower": float(lower) if len(references) > 1 and len(finite) else None,
        "upper": float(upper) if len(references) > 1 and len(finite) else None,
        "valid_fraction": len(finite) / len(samples),
        "bootstrap_valid_samples": len(finite),
        "bootstrap_samples": len(samples),
        "processes": len(references),
        "confidence_level": confidence,
        "estimate": "conditional_mean_energy_trajectory_gap",
        "reference": "conditional_microscopic_mean",
    }
    return summary, samples
