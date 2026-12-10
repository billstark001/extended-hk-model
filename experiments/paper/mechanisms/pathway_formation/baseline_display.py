"""Figure 1 display transforms; these do not alter measured activity or model state."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def _integer(value, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _vector(values, name: str, *, positive: bool = False) -> NDArray:
    result = np.array(values, dtype=float, copy=True)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite one-dimensional array")
    if (result <= 0).any() if positive else (result < 0).any():
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be {qualifier}")
    result.setflags(write=False)
    return result


def _times(values, name: str) -> NDArray:
    values = _vector(values, name)
    if not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{name} must contain integer update times")
    result = np.array(values, dtype=np.int64, copy=True)
    if len(result) > 1 and (np.diff(result) <= 0).any():
        raise ValueError(f"{name} must be strictly increasing")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class PositiveActivity:
    """Raw positive prefix and conditional-positive smoothed tail at native times."""

    solid_t: NDArray
    solid_y: NDArray
    smooth_t: NDArray
    smooth_y: NDArray
    first_zero: int | None
    support: NDArray

    def __post_init__(self):
        solid_t = _times(self.solid_t, "solid_t")
        smooth_t = _times(self.smooth_t, "smooth_t")
        solid_y = _vector(self.solid_y, "solid_y", positive=True)
        smooth_y = _vector(self.smooth_y, "smooth_y", positive=True)
        support = _vector(self.support, "support", positive=True)
        if not np.equal(support, np.floor(support)).all():
            raise ValueError("support must contain integer positive-observation counts")
        support = np.array(support, dtype=np.int64, copy=True)
        support.setflags(write=False)
        if len(solid_t) != len(solid_y) or len(smooth_t) != len(smooth_y) or len(smooth_t) != len(support):
            raise ValueError("activity display coordinates and support must have matching lengths")
        first = None if self.first_zero is None else _integer(self.first_zero, "first_zero")
        if first is None:
            if len(smooth_t):
                raise ValueError("a smoothed tail requires a first zero")
        elif (solid_t >= first).any() or (smooth_t <= first).any():
            raise ValueError("solid and smoothed samples must lie before and after the first zero")
        for name, value in (
            ("solid_t", solid_t),
            ("solid_y", solid_y),
            ("smooth_t", smooth_t),
            ("smooth_y", smooth_y),
            ("support", support),
            ("first_zero", first),
        ):
            object.__setattr__(self, name, value)


def positive_activity(values, half_window: int = 15) -> PositiveActivity:
    """Remove zeros and smooth only after the quantity's own first zero.

    For each retained positive update at ``t`` after that first zero, the mean
    uses positive observations in the inclusive raw-time window
    ``[t-half_window, t+half_window]``. It is a conditional-positive mean,
    not the time average including zero-activity rounds. Times are unchanged;
    missing zero rounds are neither reindexed nor extrapolated.
    """
    values = _vector(values, "activity")
    half_window = _integer(half_window, "half_window")
    time = np.arange(len(values), dtype=np.int64)
    zero = np.flatnonzero(values == 0)
    first = int(zero[0]) if len(zero) else None
    positive = values > 0
    before = positive if first is None else positive & (time < first)
    after = np.zeros(len(values), dtype=bool) if first is None else positive & (time > first)
    retained = time[after]
    positive_t, positive_y = time[positive], values[positive]
    low = np.searchsorted(positive_t, retained - half_window, side="left")
    high = np.searchsorted(positive_t, retained + half_window, side="right")
    # Short direct sums avoid prefix-sum cancellation in near-zero opinion tails.
    smoothed = np.array([positive_y[a:b].mean() for a, b in zip(low, high)], dtype=float)
    return PositiveActivity(time[before], values[before], retained, smoothed, first, high - low)


def mass_aligned_positions(positions, opinions) -> tuple[NDArray, dict]:
    """Rotate about the unweighted centroid to stable ``mass=1-opinion`` equilibrium.

    The mass first moment points down after rotation, giving zero gravitational
    torque and positive potential-energy curvature. A neutral (zero-moment)
    layout uses a deterministic positional principal axis instead. An isotropic
    scale then gives displayed vertical span two; all pairwise shapes survive.
    """
    original = np.array(positions, dtype=float, copy=True)
    values = np.array(opinions, dtype=float, copy=True)
    if original.ndim != 2 or original.shape[1] != 2 or original.shape[0] == 0:
        raise ValueError("positions must have nonempty shape (agents, 2)")
    if values.shape != (len(original),) or not np.isfinite(original).all() or not np.isfinite(values).all():
        raise ValueError("positions and opinions must be finite and describe the same agents")
    if ((values < -1) | (values > 1)).any():
        raise ValueError("opinions must lie in [-1, 1]")
    center = original.mean(axis=0)
    relative = original - center
    mass = 1 - values
    moment = mass @ relative
    norm = float(np.linalg.norm(moment))
    inertia = float(mass @ np.sum(relative * relative, axis=1))
    reference = float(np.sum(mass * np.linalg.norm(relative, axis=1)))
    if not np.isfinite([*center, *moment, norm, inertia, reference]).all():
        raise ValueError("layout moments must be finite")
    degenerate = norm < 1e-12 * max(1.0, reference)
    if degenerate:
        eigenvalues, vectors = np.linalg.eigh(relative.T @ relative)
        if not np.isfinite(eigenvalues).all() or eigenvalues[-1] <= 0:
            raise ValueError("coincident points cannot be normalized to a nonzero vertical span")
        direction = vectors[:, -1]
        if direction[np.argmax(np.abs(direction))] < 0:
            direction = -direction
        angle = float(np.pi / 2 - np.arctan2(direction[1], direction[0]))
    else:
        angle = float(-np.pi / 2 - np.arctan2(moment[1], moment[0]))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated = relative @ rotation.T
    after = mass @ rotated
    span = float(np.ptp(rotated[:, 1]))
    if not np.isfinite(span) or span <= 0:
        raise ValueError("layout must have nonzero vertical span after rotation")
    scale = 2 / span
    display = rotated * scale
    shift = float((display[:, 1].min() + display[:, 1].max()) / 2)
    display[:, 1] -= shift
    if not np.isfinite(display).all() or not np.isclose(np.ptp(display[:, 1]), 2, rtol=0, atol=1e-12):
        raise ValueError("isotropic layout normalization failed")
    normalized_torque = 0.0 if degenerate else float(abs(after[0]) / norm)
    curvature = 0.0 if degenerate else float(-after[1])
    if not degenerate and (normalized_torque > 1e-12 or curvature <= 0):
        raise ValueError("layout did not reach stable mass equilibrium")
    display.setflags(write=False)
    diagnostics = {
        "pivot": center.tolist(),
        "mass": "1 - current opinion",
        "angle_degrees": float(np.degrees(angle) % 360),
        "degenerate_moment": degenerate,
        "moment_before": moment.tolist(),
        "moment_after_rotation": after.tolist(),
        "normalized_torque": normalized_torque,
        "angular_acceleration_g1": 0.0 if degenerate or inertia == 0 else float(-after[0] / inertia),
        "potential_second_derivative_g1": curvature,
        "isotropic_scale": float(scale),
        "display_vertical_span": float(np.ptp(display[:, 1])),
        "display_vertical_shift": -shift,
    }
    return display, diagnostics
