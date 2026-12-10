"""Descriptive initial plateaus in nonnegative, regularly sampled time series.

Spans are measured in input samples. Support loss censors a curve at the first
missing member of its initial cohort; no unobserved tail is filled with zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PlateauRule:
    """Resolution and departure rule; tolerance is relative to the first block."""

    block_width: int = 8
    persistence: int = 2
    minimum_span: int = 16
    irregular_fraction: float = 0.25

    def __post_init__(self):
        for name in ("block_width", "persistence", "minimum_span"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.minimum_span < self.block_width:
            raise ValueError("minimum_span must cover at least one block")
        if not 0 <= self.irregular_fraction <= 1:
            raise ValueError("irregular_fraction must lie in [0, 1]")


DEFAULT_RULE = PlateauRule()


def _tolerance(value):
    if not np.isfinite(value) or not 0 < value < 1:
        raise ValueError("tolerance must lie strictly between zero and one")


def block_quality(blocks, *, start, tolerance, block_width, irregular_fraction=0.25):
    """Describe block excursions and log trend without a significance test.

    An isolated block outside the band remains visible as a quality flag. It
    does not itself imply a sustained departure.
    """
    _tolerance(tolerance)
    blocks = np.asarray(blocks, dtype=float)
    if blocks.ndim != 1 or not len(blocks) or not np.isfinite(blocks).all() or (blocks < 0).any():
        raise ValueError("quality needs finite, nonnegative blocks")
    reference = float(blocks[0])
    if reference <= 0:
        raise ValueError("quality needs a positive reference block")
    deviations = np.abs(blocks / reference - 1)
    outside = int((deviations > tolerance).sum())
    fraction = outside / len(blocks)
    weak = fraction > irregular_fraction
    out = {
        "quality_blocks": len(blocks),
        "isolated_outside_blocks": outside,
        "outside_fraction": fraction,
        "clean_band": outside == 0,
        "weak_irregular": weak,
        "quality": "weak_irregular" if weak else ("excursions" if outside else "clean"),
        "maximum_block_relative_deviation": float(deviations.max()),
        "log_slope_per_round": None,
        "fitted_change_over_span": None,
    }
    if len(blocks) >= 2 and (blocks > 0).all():
        centers = start + (np.arange(len(blocks)) + 0.5) * block_width
        slope = float(np.polyfit(centers, np.log(blocks), 1)[0])
        out["log_slope_per_round"] = slope
        out["fitted_change_over_span"] = float(np.expm1(slope * len(blocks) * block_width))
    return out


def window_quality(values, start, stop, tolerance, *, rule=DEFAULT_RULE):
    """Recompute quality inside an observed window, ignoring later excursions."""
    a = np.asarray(values, dtype=float)
    if type(start) is not int or type(stop) is not int or start < 0 or stop <= start:
        raise ValueError("invalid quality window")
    complete = (stop - start) // rule.block_width
    if a.ndim != 1 or complete < 1 or len(a) < stop or not np.isfinite(a[start:stop]).all():
        raise ValueError("quality window is not completely observed")
    blocks = a[start : start + complete * rule.block_width].reshape(complete, rule.block_width).mean(axis=1)
    return block_quality(
        blocks,
        start=start,
        tolerance=tolerance,
        block_width=rule.block_width,
        irregular_fraction=rule.irregular_fraction,
    )


def describe(values, *, n=None, selected=None, burnin=0, tolerance=0.2, rule=DEFAULT_RULE):
    """Return the stable prefix and its censoring/quality fields.

    Nonoverlapping blocks start at ``burnin``. The first full block is the
    reference. ``rule.persistence`` successive blocks must leave its relative
    band on the same side to confirm an exit. The reported endpoint is the
    start of that first departing block. Unconfirmed tail blocks are excluded
    from the censored lower bound. ``n`` gives sample support at each time;
    it must never exceed the original cohort size ``selected``.
    """
    _tolerance(tolerance)
    if type(burnin) is not int or burnin < 0:
        raise ValueError("burnin must be a nonnegative integer")
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("a finite, nonnegative native-time curve is required")
    if n is None:
        if selected not in (None, 1):
            raise ValueError("selected requires a sample-support curve")
        counts, selected = np.ones(len(a), dtype=int), 1
    else:
        counts = np.asarray(n)
        if (
            type(selected) is not int
            or selected < 1
            or counts.shape != a.shape
            or not np.isfinite(counts).all()
            or (counts != np.floor(counts)).any()
            or (counts < 0).any()
            or (counts > selected).any()
        ):
            raise ValueError("invalid sample support")
        counts = counts.astype(int)
    lost = np.flatnonzero(counts < selected)
    complete_stop = int(lost[0]) if len(lost) else len(a)
    nb = max(0, complete_stop - burnin) // rule.block_width
    out = {
        "burnin": burnin,
        "tolerance": tolerance,
        "block_width": rule.block_width,
        "persistence_blocks": rule.persistence,
        "minimum_span": rule.minimum_span,
        "observed_stop": len(a),
        "full_cohort_stop": complete_stop,
        "support_changed": complete_stop < len(a),
        "selected": selected,
        "n_first": int(counts[0]) if len(counts) else 0,
        "n_last": int(counts[-1]) if len(counts) else 0,
        "complete_blocks": nb,
        "status": "insufficient_support",
        "plateau_start": burnin,
        "plateau_stop": None,
        "observed_stable_span": None,
        "exit_direction": None,
        "right_censored": True,
        "reference": None,
        "tail_reference_ratio": None,
        "maximum_block_relative_deviation": None,
        "isolated_outside_blocks": None,
        "outside_fraction": None,
        "clean_band": None,
        "weak_irregular": None,
        "quality": None,
        "quality_blocks": None,
        "pending_tail_blocks": 0,
        "pending_tail_direction": None,
        "complete_block_stop": burnin + nb * rule.block_width,
        "log_slope_per_round": None,
        "fitted_change_over_span": None,
    }
    if nb < 1:
        return out
    blocks = a[burnin : burnin + nb * rule.block_width].reshape(nb, rule.block_width).mean(axis=1)
    reference = float(blocks[0])
    out["reference"] = reference
    if reference <= 0:
        out["status"] = "zero_reference"
        return out
    ratios = blocks / reference
    signs = np.where(ratios < 1 - tolerance, -1, np.where(ratios > 1 + tolerance, 1, 0))
    exit_index, direction = None, None
    for i in range(1, nb - rule.persistence + 1):
        if signs[i] != 0 and np.all(signs[i : i + rule.persistence] == signs[i]):
            exit_index = i
            direction = "decline" if signs[i] < 0 else "rise"
            break
    pending = 0
    if exit_index is None and signs[-1] != 0:
        sign = signs[-1]
        for value in signs[::-1]:
            if value != sign:
                break
            pending += 1
        out["pending_tail_blocks"] = pending
        out["pending_tail_direction"] = "decline" if sign < 0 else "rise"
    stop_block = nb - pending if exit_index is None else exit_index
    span = stop_block * rule.block_width
    out.update(
        plateau_stop=burnin + span,
        observed_stable_span=span,
        exit_direction=direction,
        right_censored=exit_index is None,
        tail_reference_ratio=float(ratios[-1]),
    )
    out.update(
        block_quality(
            blocks[:stop_block],
            start=burnin,
            tolerance=tolerance,
            block_width=rule.block_width,
            irregular_fraction=rule.irregular_fraction,
        )
    )
    if span < rule.minimum_span:
        out["status"] = "early_transition" if exit_index is not None else "insufficient_support"
    elif out["weak_irregular"]:
        out["status"] = "weak_irregular_prefix"
    elif exit_index is None:
        out["status"] = "quasi_plateau_right_censored"
    else:
        out["status"] = f"quasi_plateau_then_{direction}"
    return out
