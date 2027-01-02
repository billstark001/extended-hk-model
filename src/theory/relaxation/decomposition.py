"""Signed edge-energy loss moments and symmetric policy contrasts."""

import numpy as np

from ..release import release_clock
from .curves import _ensemble


def _ratio(numerator, denominator, *, positive=False):
    valid = denominator > 1e-12 if positive else np.abs(denominator) > 1e-12
    return np.divide(numerator, denominator, where=valid, out=np.full(np.shape(valid), np.nan))[()]


def _log_ratio(x, y):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((x > 0) & (y > 0), np.log(x / y), np.nan)[()]


def _clock_parts(tau, energy, late):
    """Use the shared sample-count guard and the curve's own terminal median."""
    clock = release_clock(tau, energy)
    if late >= tau[-1]:
        area = 0.0 if late == tau[-1] and np.isfinite(clock.area) else np.nan
    else:
        at = np.searchsorted(tau, late, side="right")
        start = np.interp(late, tau, clock.survival)
        area = float(np.trapezoid(np.r_[start, clock.survival[at:]], x=np.r_[late, tau[at:]]))
    return clock.area, clock.plateau, clock.amplitude, area


def summarize(tau, curves, *, cutoff, weights=None, late=20.0):
    """Estimate clocks and the loss decomposition on the same conditional mean.

    Pass aligned (3, time) or (process, 3, time) inputs. A matrix of whole-
    process weights returns an array of estimates for each diagnostic. The
    split ends at cutoff. Only total energy contributes to its later remainder.
    Signed centroids can fall outside the window or be undefined at zero loss.
    """
    return summarize_windows(tau, curves, cutoffs=(cutoff,), weights=weights, late=late)[0]


def summarize_windows(tau, curves, *, cutoffs, weights=None, late=20.0):
    """Evaluate ordered loss splits with one pair of release clocks per conditional mean."""
    tau, paths, w = _ensemble(tau, curves, weights)
    indices = []
    for cutoff in cutoffs:
        k = int(np.argmin(np.abs(tau - cutoff)))
        if k == 0 or not np.isclose(tau[k], cutoff, atol=1e-10, rtol=0):
            raise ValueError("cutoff must be a positive sample on the analysis grid")
        indices.append(k)
    if not np.isfinite(late) or late < 0:
        raise ValueError("late window must start at a finite nonnegative time")
    out = {}
    for i, key in enumerate(("rho", "edge")):
        # Re-estimate the plateau on each resampled mean, bounding temporary storage.
        estimates: list[tuple[float, float, float, float]] = []
        rows = np.atleast_2d(w)
        for first in range(0, len(rows), 128):
            means = rows[first : first + 128] @ paths[:, i]
            estimates.extend(_clock_parts(tau, mean, late) for mean in means)
        parts = np.array(estimates).reshape((*w.shape[:-1], 4))
        for j, name in enumerate((key, "c_" + key, "amp_" + key, key + "_late")):
            out[name] = parts[..., j][()]

    # Midpoint weighting integrates the piecewise-linear residual exactly.
    # Linear sums commute with bootstrap averaging, unlike the centroid ratios.
    mid = (tau[1:] + tau[:-1]) / 2
    loss = -np.diff(paths[:, 1], axis=1)
    rewiring = -np.diff(paths[:, 2], axis=1)
    endpoint_gap = (w @ paths[:, 1, -1]) - out["c_edge"]
    out["Delta"] = _log_ratio(out["edge"], out["rho"])
    return tuple(_split(out.copy(), w, tau[-1], endpoint_gap, mid, loss, rewiring[:, :k]) for k in indices)


def _split(out, w, horizon, endpoint_gap, mid, loss, rewiring):
    k = rewiring.shape[1]
    for key, values in (("R", rewiring), ("M", loss[:, :k] - rewiring)):
        total = w @ values.sum(axis=1)
        moment = w @ (values @ mid[:k])
        out["L_" + key], out["J_" + key] = total, moment
        out["mu_" + key] = _ratio(moment, total)

    total = out["L_R"] + out["L_M"]
    centroid = _ratio(out["J_R"] + out["J_M"], total)
    out["w"] = _ratio(out["L_R"], total)
    out["gap"] = out["mu_M"] - out["mu_R"]
    out["tail_loss"] = w @ loss[:, k:].sum(axis=1)
    out["tail_moment"] = w @ (loss[:, k:] @ mid[k:])
    out["eta_ref"] = _ratio((horizon - centroid) * endpoint_gap, out["amp_edge"], positive=True)
    out["eta_tail"] = _ratio(out["tail_moment"] - centroid * out["tail_loss"], out["amp_edge"], positive=True)
    out["eta"] = out["eta_ref"] + out["eta_tail"]
    moment = out["J_R"] + out["J_M"] + out["tail_moment"] + horizon * endpoint_gap
    out["moment_residual"] = _ratio(moment, out["amp_edge"], positive=True) - out["edge"]
    return out


def contrast(base, opinion):
    """Decompose opinion minus baseline. The log-ratio drop uses baseline minus opinion."""
    delta = {"d_" + key: opinion[key] - base[key] for key in base}
    mean_share = (base["w"] + opinion["w"]) / 2
    delta.update(
        share=-0.5 * (base["gap"] + opinion["gap"]) * delta["d_w"],
        timing_R=mean_share * delta["d_mu_R"],
        timing_M=(1 - mean_share) * delta["d_mu_M"],
        remainder=delta["d_eta_tail"],
        ref=delta["d_eta_ref"],
        node_factor=_ratio(opinion["rho"], base["rho"], positive=True),
        edge_factor=_ratio(opinion["edge"], base["edge"], positive=True),
        log_node=_log_ratio(opinion["rho"], base["rho"]),
        log_edge=_log_ratio(opinion["edge"], base["edge"]),
        drop=-delta["d_Delta"],
    )
    terms = ("share", "timing_R", "timing_M", "remainder", "ref")
    delta["balance"] = sum(delta[key] for key in terms) - delta["d_edge"]
    return delta


def full_contrast(base, opinion):
    """Split the full log edge change with the logarithmic mean of the two clocks.

    Replacement uses the normalized first moment over the entire horizon.
    The remaining contribution includes the terminal-reference correction.
    """
    delta = contrast(base, opinion)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = delta["d_edge"] / base["edge"]
        # log1p(x)/x tends to one as the two positive clocks coincide.
        inverse = np.divide(np.log1p(x), x, where=x != 0, out=np.ones_like(x)) / base["edge"]
        inverse = np.where((base["edge"] > 0) & (opinion["edge"] > 0), inverse, np.nan)
    replacement = _ratio(opinion["J_R"], opinion["amp_edge"], positive=True) - _ratio(
        base["J_R"], base["amp_edge"], positive=True
    )
    delta["log_replacement"] = replacement * inverse
    delta["log_post"] = delta["log_edge"] - delta["log_replacement"]
    return delta
