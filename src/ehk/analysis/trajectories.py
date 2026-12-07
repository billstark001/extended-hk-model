from dataclasses import dataclass
from typing import Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import trapezoid
from scipy.stats import gaussian_kde


@dataclass(frozen=True, slots=True)
class ThresholdAttainment:
    """First detected threshold crossing and its adjacent saved observations."""

    reached: bool
    time: float | None
    lower_step: float | None
    upper_step: float | None
    lower_value: float | None
    upper_value: float | None


def first_threshold_attainment(steps, values, threshold=.8) -> ThresholdAttainment:
    """Estimate the first upcrossing on a saved piecewise-linear trajectory.

    This uses raw simulation steps, not activity-normalized time. Initial
    attainment is recorded at the first step; an unreached threshold has no
    assigned time. A first crossing need not be persistent, and crossings
    followed by a return between saved samples cannot be recovered here.
    """
    x = np.asarray(steps, dtype=float)
    y = np.asarray(values, dtype=float)
    if (x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or x[0] < 0 or not np.all(np.diff(x) > 0)
            or not np.isfinite(threshold)):
        raise ValueError("threshold attainment requires finite, aligned values and increasing nonnegative steps")
    reached = np.flatnonzero(y >= threshold)
    if not len(reached):
        return ThresholdAttainment(False, None, None, None, None, None)
    upper = int(reached[0])
    lower = max(0, upper - 1)
    lo, hi = float(x[lower]), float(x[upper])
    yl, yh = float(y[lower]), float(y[upper])
    time = hi if upper == 0 else lo + (threshold - yl) / (yh - yl) * (hi - lo)
    return ThresholdAttainment(True, float(time), lo, hi, yl, yh)


def linear_func(x, a, b):
    """Simple linear function: f(x) = a*x + b"""
    return a * x + b


def scale_array(arr: NDArray, range_from: Tuple[float, float], range_to: Tuple[float, float]):
    """Scale array from one range to another"""
    a, b = range_from
    c, d = range_to
    return c + ((d - c) / (b - a)) * (arr - a)


def transform_kde(
    data: NDArray,
    lower: float | None = None,  # pyright: ignore[reportRedeclaration]
    upper: float | None = None,  # pyright: ignore[reportRedeclaration]
):
    """Transform data using KDE with arctanh transformation"""
    if lower is None:
        lower: float = data.min()
    if upper is None:
        upper: float = data.max()

    scaled_data = scale_array(data, (lower, upper), (-1, 1))
    transformed_data = np.arctanh(scaled_data)
    kde = gaussian_kde(transformed_data)

    def density(x):
        scaled_x = scale_array(x, (lower, upper), (-1, 1))
        transformed_x = np.arctanh(scaled_x)
        trsf_density_inv = 1 - np.tanh(scaled_x) ** 2
        return kde(transformed_x) * np.abs(2 / (upper - lower) * (1 / trsf_density_inv))

    return density


def partition_data(grad: NDArray, y: NDArray, consensual: NDArray, threshold=0.8):
    """Partition data based on gradient and consensus"""
    p2_mask = grad < threshold
    p1_mask = grad >= threshold

    polarized = np.logical_not(consensual)

    d_p2_p = y[np.logical_and(p2_mask, polarized)]
    d_p2_c = y[np.logical_and(p2_mask, consensual)]
    d_p1_p = y[np.logical_and(p1_mask, polarized)]
    d_p1_c = y[np.logical_and(p1_mask, consensual)]

    d = [d_p2_p, d_p2_c, d_p1_p, d_p1_c]
    means = np.array([np.mean(dd) for dd in d])
    std_devs = np.array([np.std(dd) for dd in d])
    return means, std_devs


def piecewise_linear_integral_trapz(x: np.ndarray, y: np.ndarray, a: float, b: float):
    # Normalize the interval orientation.
    if a > b:
        a, b = b, a

    # Include interval endpoints.
    x_new = np.sort(np.concatenate([x, [a, b]]))
    y_new = np.interp(x_new, x, y)

    # Keep points inside the interval.
    mask = (x_new >= a) & (x_new <= b)
    x_new = x_new[mask]
    y_new = y_new[mask]

    # Integrate the clipped curve.
    return trapezoid(y_new, x_new)
