"""Resampling primitives; experiment modules choose independent sampling units."""

from dataclasses import dataclass

import numpy as np


def box_summary(values, weights=None):
    """Return finite-sample box statistics without inventing an empty estimate.

    Unweighted quartiles use linear interpolation (NumPy's default/type 7).
    Weighted quartiles are left quantiles of the normalized empirical CDF;
    weights describe the target mixture, not a claim of independent replicates.
    Whiskers end at observed values inside the 1.5-IQR fences. If rounded
    interpolated quartiles leave no observation inside those fences, retain
    the quartiles and use the nearest observations bracketing q1 and q3.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("one-dimensional finite values required")
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        if w.shape != x.shape or not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError("finite nonnegative weights matching values required")
        positive = w > 0
        x, w = x[positive], w[positive]
    if not len(x):
        return dict(n=0, mean=None, q1=None, median=None, q3=None,
                    whisker_low=None, whisker_high=None, minimum=None, maximum=None)
    if weights is None:
        q1, median, q3 = np.quantile(x, (.25, .5, .75), method="linear")
        mean = float(x.mean())
    else:
        order = np.argsort(x, kind="stable")
        ordered, cumulative = x[order], np.cumsum(w[order])
        total = cumulative[-1]
        indices = np.minimum(np.searchsorted(cumulative, np.asarray((.25, .5, .75)) * total,
                                             side="left"), len(ordered) - 1)
        q1, median, q3 = ordered[indices]
        mean = float(np.dot(x, w / total))
    spread = q3 - q1
    inside = x[(x >= q1 - 1.5 * spread) & (x <= q3 + 1.5 * spread)]
    if len(inside):
        whisker_low, whisker_high = inside.min(), inside.max()
    else:
        # Two nearby values can have type-7 quartiles all round to the same
        # floating-point number between them. The resulting zero-width fence
        # contains neither observation. Preserve both the quantile convention
        # and observed whisker support, without widening ordinary fences.
        whisker_low = x[x <= q1].max()
        whisker_high = x[x >= q3].min()
    return dict(n=int(len(x)), mean=mean, q1=float(q1), median=float(median), q3=float(q3),
                whisker_low=float(whisker_low), whisker_high=float(whisker_high),
                minimum=float(x.min()), maximum=float(x.max()))


def bootstrap_mean(values, seed=20261006):
    """Return the sample mean and a seeded 95% percentile interval from 2,000 resamples.

    An empty sample has no mean; fewer than two values have no interval. Callers
    must supply independent statistical units rather than correlated branches.
    """
    x = np.asarray(values, float)
    if not len(x):
        return {"n": 0, "mean": None, "lower": None, "upper": None}
    if len(x) == 1:
        return {"n": 1, "mean": float(x[0]), "lower": None, "upper": None}
    rng = np.random.default_rng(seed)
    means = x[rng.integers(len(x), size=(2000, len(x)))].mean(axis=1)
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "lower": float(np.quantile(means, 0.025)),
        "upper": float(np.quantile(means, 0.975)),
    }


def bootstrap_weights(count, protocol):
    """Return a (bootstrap_samples, count) matrix of normalized multinomial weights using the protocol seed."""
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    return rng.multinomial(count, np.full(count, 1 / count), size=protocol["bootstrap_samples"]) / count


def mean_interval(values, weights, confidence):
    """Return the mean and percentile interval of weights @ values.

    confidence is a fraction in (0, 1). If any value is nonfinite, report the mean
    of finite entries and valid_processes, but suppress the interval.
    """
    values = np.asarray(values, float)
    valid = np.isfinite(values)
    if not valid.all():
        return {
            "mean": float(values[valid].mean()) if valid.any() else None,
            "lower": None,
            "upper": None,
            "valid_processes": int(valid.sum()),
        }
    tail = (1 - confidence) / 2
    boot = weights @ values
    low, high = np.quantile(boot, (tail, 1 - tail))
    return {
        "mean": float(values.mean()),
        "lower": float(low) if len(values) > 1 else None,
        "upper": float(high) if len(values) > 1 else None,
        "valid_processes": len(values),
    }


def hierarchical_weights(cluster_sizes, protocol):
    """Resample independent initial states, then process branches within each.

    Each initial state has equal weight even with unequal branch counts.
    The returned weights act on concatenated branch arrays in cluster order.
    """
    sizes = np.asarray(cluster_sizes, int)
    if sizes.ndim != 1 or not len(sizes) or np.any(sizes < 1):
        raise ValueError("positive cluster sizes required")
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    count = protocol["bootstrap_samples"]
    offsets = np.r_[0, sizes.cumsum()]
    weights = np.zeros((count, sizes.sum()))
    for b in range(count):
        for i in rng.integers(len(sizes), size=len(sizes)):
            picks = rng.integers(sizes[i], size=sizes[i])
            weights[b, offsets[i] : offsets[i + 1]] += np.bincount(picks, minlength=sizes[i]) / (len(sizes) * sizes[i])
    return weights


def paired_difference(left, right, *, confidence=0.95, identifiable=True):
    """Percentile interval of paired bootstrap differences; nonfinite samples stay invalid."""
    delta = np.asarray(left, float) - np.asarray(right, float)
    good = np.isfinite(delta)
    tail = (1 - confidence) / 2
    lo, hi = np.quantile(delta[good], [tail, 1 - tail]) if good.any() else (np.nan, np.nan)
    return {
        "lower": float(lo) if identifiable else None,
        "upper": float(hi) if identifiable else None,
        "valid_fraction": float(good.mean()),
    }


def clustered_interval(clusters, weights, *, confidence=0.95):
    """Equal-initial point estimate and hierarchical percentile interval for scalars."""
    values = np.concatenate(clusters)
    center = float(np.mean([np.mean(c) for c in clusters]))
    tail = (1 - confidence) / 2
    boot = weights @ values
    lo, hi = np.quantile(boot, [tail, 1 - tail])
    return {
        "mean": center,
        "lower": float(lo) if len(clusters) > 1 else None,
        "upper": float(hi) if len(clusters) > 1 else None,
    }


@dataclass(frozen=True, kw_only=True)
class StudentMeanInterval:
    n: int
    mean: float | None
    lo: float | None
    hi: float | None


def student_t_mean_interval(values, *, confidence=.95):
    """Student t interval across finite independent observations; singleton has no interval."""
    from scipy.stats import t

    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return StudentMeanInterval(n=0, mean=None, lo=None, hi=None)
    mean = float(values.mean())
    if n == 1:
        return StudentMeanInterval(n=1, mean=mean, lo=None, hi=None)
    half = float(t.ppf((1 + confidence) / 2, n - 1) * values.std(ddof=1) / np.sqrt(n))
    return StudentMeanInterval(n=n, mean=mean, lo=mean-half, hi=mean+half)
