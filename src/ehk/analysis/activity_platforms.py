"""R/V plateau windows and algorithm contrasts from completed activity prefixes.

All values are per agent-round. Windows use the full initial run cohort;
bootstrap contrasts preserve each run's joint R,V means and independently
resample the two recommendation algorithms. Intervals condition on the chosen
common window, not on its estimated boundaries.
"""

from __future__ import annotations

import math

import numpy as np

from common.plateau import DEFAULT_RULE, PlateauRule, describe, window_quality
from common.statistics import student_t_mean_interval

POLICIES = ("StructureM9", "OpinionM9")
METRICS = ("R", "V")
LEGACY_METRICS = ("h_inferred", "m_inferred")


def estimate(values):
    """Between-run mean, sample SD and 95% Student t interval; no zero filtering."""
    a = np.asarray(values, float)
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError("finite scalar run estimates required")
    result = student_t_mean_interval(a)
    return {
        "n": result.n,
        "mean": result.mean,
        "sd": float(a.std(ddof=1)) if len(a) > 1 else None,
        "low": result.lo,
        "high": result.hi,
    }


def curve_diagnostics(runs, burnin, tolerance, *, rule=DEFAULT_RULE):
    """Use the full initial cohort; later support loss censors the diagnostic."""
    maximum = max(len(a) for _, a in runs)
    dense = np.full((len(runs), maximum, 2), np.nan)
    for i, (_, values) in enumerate(runs):
        dense[i, : len(values)] = values
    n = np.isfinite(dense[:, :, 0]).sum(axis=0)
    means = np.nansum(dense, axis=0) / n[:, None]
    return {
        metric: describe(means[:, i], n=n, selected=len(runs), burnin=burnin, tolerance=tolerance, rule=rule)
        for i, metric in enumerate(("R", "V"))
    }


def long_prefix(info, minimum_span=16):
    """Whether a diagnostic has a positive, sufficiently resolved observed prefix."""
    return (
        info["observed_stable_span"] is not None
        and info["observed_stable_span"] >= minimum_span
        and info["reference"] > 0
    )


def qualities_within(runs, start, stop, tolerance, *, rule=DEFAULT_RULE):
    """Describe R,V means inside W; every input matrix must observe all of W."""
    if any(len(a) < stop for _, a in runs):
        raise ValueError("quality window loses an original cohort member")
    mean = np.stack([a[:stop] for _, a in runs]).mean(axis=0)
    return {
        metric: window_quality(mean[:, i], start, stop, tolerance, rule=rule) for i, metric in enumerate(("R", "V"))
    }


def combined_quality(items):
    """Combine quality flags without replacing individual curve diagnostics."""
    infos = list(items)
    weak = any(v["weak_irregular"] for v in infos)
    clean = all(v["clean_band"] for v in infos)
    return {
        "window_quality": "weak_irregular" if weak else ("clean" if clean else "excursions"),
        "clean_band": clean,
        "weak_irregular": weak,
        "outside_fraction_max": max(v["outside_fraction"] for v in infos),
        "outside_blocks_total": sum(v["isolated_outside_blocks"] for v in infos),
        "maximum_block_relative_deviation": max(v["maximum_block_relative_deviation"] for v in infos),
    }


def common_window(s, o, burnin, tolerance, *, rule=DEFAULT_RULE):
    """Intersect both algorithms' R,V prefixes and recompute quality inside W.

    Each algorithm is a list of ``(identity, values)`` records, with values of
    shape ``(observed_rounds, 2)`` and columns R,V. Returns a window dictionary
    and separate curve diagnostics; an unresolved intersection has no stop.
    """
    descriptors = {
        policy: curve_diagnostics(runs, burnin, tolerance, rule=rule) for policy, runs in zip(POLICIES, (s, o))
    }
    flat = [(policy, metric, info) for policy, own in descriptors.items() for metric, info in own.items()]
    header = {
        "burnin": burnin,
        "tolerance": tolerance,
        "start": burnin,
        "stop": None,
        "span": None,
        "status": "unresolved_or_short",
        "right_censored": None,
        "limiter": None,
    }
    for policy, metric, info in flat:
        header[f"{policy}_{metric}_status"] = info["status"]
        header[f"{policy}_{metric}_full_cohort_stop"] = info["full_cohort_stop"]
        header[f"{policy}_{metric}_observed_stop"] = info["observed_stop"]
        header[f"{policy}_{metric}_candidate_stop"] = info["plateau_stop"]
    if not all(long_prefix(info, rule.minimum_span) for _, _, info in flat):
        return header, descriptors
    stop = min(info["plateau_stop"] for _, _, info in flat)
    if stop - burnin < rule.minimum_span:
        return header, descriptors
    limiting = [(p, m, v) for p, m, v in flat if v["plateau_stop"] == stop]
    within = {
        policy: qualities_within(runs, burnin, stop, tolerance, rule=rule) for policy, runs in zip(POLICIES, (s, o))
    }
    quality = combined_quality(v for own in within.values() for v in own.values())
    header.update(quality)
    for policy, own in within.items():
        for metric, info in own.items():
            for key, value in info.items():
                header[f"{policy}_{metric}_W_{key}"] = value
    header.update(
        stop=stop,
        span=stop - burnin,
        status="weak_irregular_common_prefix" if quality["weak_irregular"] else "common_observed_quasi_plateau",
        right_censored=any(v["right_censored"] for _, _, v in limiting),
        limiter=";".join(
            f"{p}:{m}:{'censored' if v['right_censored'] else v['exit_direction']}" for p, m, v in limiting
        ),
    )
    return header, descriptors


def window_arrays(runs, start, stop, alpha=None, q=None, *, legacy_coefficients=False):
    """Return one R,V mean per run, shape (runs,2), on the same observed W.

    Historical compatibility adds R/q,V/alpha as columns 2,3 on request. No
    missing tail or zero observation is removed when computing run means.
    """
    if any(len(a) < stop for _, a in runs):
        raise ValueError("common window lost an original cohort member")
    if start < 0 or stop <= start:
        raise ValueError("invalid averaging window")
    base = np.asarray([a[start:stop].mean(axis=0) for _, a in runs])
    if not legacy_coefficients:
        return base
    if alpha is None or q is None or min(alpha, q) <= 0:
        raise ValueError("positive alpha,q required for historical h/m rescaling")
    return np.column_stack((base, base[:, 0] / q, base[:, 1] / alpha))


def own_metric_values(runs, metric, info, alpha=None, q=None, *, minimum_span=16, legacy_coefficients=False):
    """Average one activity over its own curve window; unresolved returns None."""
    if metric not in METRICS:
        raise ValueError("activity metric must be R or V")
    if not long_prefix(info, minimum_span):
        return None
    start, stop = info["plateau_start"], info["plateau_stop"]
    if any(len(a) < stop for _, a in runs):
        raise ValueError("single-metric window loses an original cohort member")
    i = 0 if metric == "R" else 1
    divisor = (q if metric == "R" else alpha) if legacy_coefficients else 1.0
    if divisor is None or divisor <= 0:
        raise ValueError("positive alpha,q required for historical h/m rescaling")
    return np.asarray([a[start:stop, i].mean() / divisor for _, a in runs])


def bootstrap_contrasts(s, o, rng, repetitions, *, legacy_coefficients=False):
    """Return O/S mean-activity ratios and their relative R/V factor.

    Matrices contain one R,V mean per run on the same W. Algorithms are
    resampled independently and each run's columns stay together. Returned
    95% percentile intervals condition on W. Zero denominators remain
    unestimated, with the count of valid bootstrap draws reported explicitly.
    """
    s, o = np.asarray(s, float), np.asarray(o, float)
    if (
        s.ndim != 2
        or o.ndim != 2
        or not np.isfinite(s).all()
        or not np.isfinite(o).all()
        or (s < 0).any()
        or (o < 0).any()
    ):
        raise ValueError("finite nonnegative run-activity matrices required")
    if repetitions < 1 or min(len(s), len(o)) < 1:
        raise ValueError("positive bootstrap repetitions and nonempty algorithms required")
    metrics = METRICS + LEGACY_METRICS if legacy_coefficients else METRICS
    if s.shape[1] != len(metrics) or o.shape[1] != len(metrics):
        raise ValueError("activity columns differ from requested metrics")
    ss = s[rng.integers(len(s), size=(repetitions, len(s)))].mean(axis=1)
    oo = o[rng.integers(len(o), size=(repetitions, len(o)))].mean(axis=1)
    sm, om = s.mean(axis=0), o.mean(axis=0)
    rows = []
    for i, metric in enumerate(metrics):
        good = (ss[:, i] > 0) & (min(len(s), len(o)) >= 2)
        sample = oo[good, i] / ss[good, i]
        point = om[i] / sm[i] if sm[i] > 0 else None
        rows.append(
            {
                "metric": metric,
                "ratio_O_over_S": float(point) if point is not None else None,
                "bootstrap_valid": int(good.sum()),
                "bootstrap_repetitions": repetitions,
                "low": float(np.quantile(sample, 0.025)) if len(sample) else None,
                "high": float(np.quantile(sample, 0.975)) if len(sample) else None,
            }
        )
    good = (ss[:, 0] > 0) & (ss[:, 1] > 0) & (oo[:, 1] > 0) & (min(len(s), len(o)) >= 2)
    sample = (oo[good, 0] / oo[good, 1]) / (ss[good, 0] / ss[good, 1])
    point = (om[0] / om[1]) / (sm[0] / sm[1]) if min(sm[0], sm[1], om[1]) > 0 else None
    rows.append(
        {
            "metric": "F_mean_R_over_mean_V",
            "ratio_O_over_S": float(point) if point is not None else None,
            "bootstrap_valid": int(good.sum()),
            "bootstrap_repetitions": repetitions,
            "low": float(np.quantile(sample, 0.025)) if len(sample) else None,
            "high": float(np.quantile(sample, 0.975)) if len(sample) else None,
        }
    )
    return rows


def single_run_checks(identity, values, burnins=(0, 8), *, rule=DEFAULT_RULE, tolerance=0.2, event_targets=(100, 200)):
    """Per-run sensitivity is noise-aware and secondary to cell-mean curves."""
    out = []
    q, nodes = identity["q"], identity["nodes"]
    if q <= 0 or nodes < 1 or any(target < 1 for target in event_targets):
        raise ValueError("positive node count, rewiring probability and event targets required")
    for burnin in burnins:
        for target in event_targets:
            width = 2 ** math.ceil(math.log2(max(rule.block_width, target / (nodes * q))))
            diagnostic = describe(
                values[:, 0],
                burnin=burnin,
                rule=PlateauRule(
                    width, rule.persistence, max(rule.minimum_span, rule.persistence * width), rule.irregular_fraction
                ),
                tolerance=tolerance,
            )
            actual = round(values[burnin : burnin + width, 0].sum() * nodes)
            diagnostic.update(event_target=target, reference_completed_events=actual)
            if len(values) < burnin + width or actual < target:
                diagnostic["status"] = "unresolved_event_resolution"
            out.append(identity | {"metric": "R"} | diagnostic)
        diagnostic = describe(values[:, 1], burnin=burnin, tolerance=tolerance, rule=rule)
        out.append(identity | {"metric": "V", "event_target": 0, "reference_completed_events": None} | diagnostic)
    return out
