"""Conditional endpoint distribution errors on a common opinion grid."""

import numpy as np

from common.numerics.distributions import rebin_matrix


def project_node_mass(mass, source_bins, comparison_bins):
    """Transfer a histogram on [-1, 1] to the comparison cells without losing mass."""
    if not 1 < comparison_bins <= source_bins:
        raise ValueError("comparison grid must have 2 or more cells and not refine the observed mesh")
    mass = np.asarray(mass, float)
    if mass.shape != (source_bins,) or not np.isfinite(mass).all() or (mass < 0).any():
        raise ValueError("expected a finite nonnegative node distribution on the declared grid")
    projected = rebin_matrix(source_bins, comparison_bins) @ mass
    if not np.isclose(projected.sum(), 1, rtol=0, atol=1e-9):
        raise ValueError("comparison grid does not have unit mass")
    return projected / projected.sum()


def conditional_w1_statistics(masses, predicted, weights, *, confidence=0.95):
    """W1 of the conditional mean on equally spaced cell centers in [-1, 1].

    The same process weights can be reused across meshes and energy channels.
    Each bootstrap replicate computes its own mean distribution before W1.
    """
    masses, predicted, weights = (np.asarray(v, float) for v in (masses, predicted, weights))
    if masses.ndim != 2 or not len(masses) or masses.shape[1] < 2 or predicted.shape != masses.shape[1:]:
        raise ValueError("expected process-by-cell masses and a matching prediction")
    if weights.ndim != 2 or not len(weights) or weights.shape[1] != len(masses) or not 0 < confidence < 1:
        raise ValueError("invalid conditional bootstrap design")
    for array in (masses, predicted, weights):
        if (
            not np.isfinite(array).all()
            or (array < 0).any()
            or not np.allclose(array.sum(axis=-1), 1, rtol=0, atol=1e-9)
        ):
            raise ValueError("invalid probability masses or bootstrap weights")

    def distance(mean):
        # On a uniform grid the integral of |F - G| is a finite sum. The CDF
        # difference past the last center must be zero by conservation.
        return np.abs(np.cumsum(mean - predicted, axis=-1)[..., :-1]).sum(axis=-1) * (2 / len(predicted))

    point = float(distance(masses.mean(0)))
    if len(masses) == 1:
        return {"w1": point, "w1_lower": None, "w1_upper": None}
    tail = (1 - confidence) / 2
    low, high = np.quantile(distance(weights @ masses), [tail, 1 - tail])
    return {"w1": point, "w1_lower": float(low), "w1_upper": float(high)}
