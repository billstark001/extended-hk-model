"""Validate and draw observed per-agent activity curves.

Tables contain one row per parameter/policy/metric/native update, with run-level
mean, SD, interval and support. Zero activity remains observed data; later loss
of initial support is marked without padding or smoothing the curve.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter

KEY = ["slice", "alpha", "q", "p", "policy"]
TIME_KEY = KEY + ["step", "metric"]
POLICIES = {"StructureM9": ("Structure", "#246EA6"), "OpinionM9": ("Opinion", "#D47727")}
METRICS = {
    "R": r"Completed rewiring $R(t)$",
    "V": r"Opinion activity $V(t)$",
    "h_inferred": r"Rescaled rewiring $R(t)/q$",
    "m_inferred": r"Rescaled opinion activity $V(t)/\alpha$",
}


def validate_time_table(table: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted copy after checking complete native-time/support records.

    R and V are required. Legacy h/m columns remain supported as explicitly
    rescaled activities. Every metric must share time and cohort support.
    """
    required = set(TIME_KEY + ["selected", "n", "mean", "sd", "low", "high"])
    if not required.issubset(table.columns):
        raise ValueError(f"missing columns: {sorted(required - set(table.columns))}")
    if table.empty or table.duplicated(TIME_KEY).any():
        raise ValueError("empty or duplicated parameter/time/metric rows")
    if not {"R", "V"}.issubset(table.metric) or not set(table.metric).issubset(METRICS):
        raise ValueError("R,V required; only known activity metrics are supported")
    if not set(table.policy).issubset(POLICIES):
        raise ValueError("unknown recommendation algorithm")
    numeric = table[["step", "n", "selected", "mean", "alpha", "q", "p"]]
    if not np.isfinite(numeric).all().all():
        raise ValueError("nonfinite observed value or support")
    integers = table[["step", "n", "selected"]].to_numpy()
    if not np.equal(integers, np.floor(integers)).all() or (table.step < 0).any():
        raise ValueError("step and support must be nonnegative integers")
    if (table.n < 1).any() or (table.n > table.selected).any() or (table["mean"] < 0).any():
        raise ValueError("invalid support or negative activity")
    if (table[["alpha", "q"]] <= 0).any().any() or not table.p.between(0, 1).all():
        raise ValueError("invalid activity parameters")
    if ((table.n > 1) & table[["sd", "low", "high"]].isna().any(axis=1)).any():
        raise ValueError("missing mean interval for a multiple-run cell")
    if np.isinf(table[["sd", "low", "high"]]).any().any() or (table.sd < 0).any():
        raise ValueError("invalid activity interval")
    if ((table["low"] > table["mean"]) | (table["high"] < table["mean"])).any():
        raise ValueError("mean interval does not contain the estimate")
    table = table.sort_values(TIME_KEY).copy()
    metrics = set(table.metric)
    for _, cell in table.groupby(KEY, sort=False):
        if set(cell.metric) != metrics:
            raise ValueError("all cells must contain the same activity metrics")
        supports = []
        for _, own in cell.groupby("metric", sort=False):
            steps = own.step.to_numpy(dtype=int)
            if not np.array_equal(steps, np.arange(steps[-1] + 1)):
                raise ValueError("time rows must start at zero and be consecutive")
            if own.selected.nunique() != 1 or (np.diff(own.n) > 0).any():
                raise ValueError("selected support must be fixed and observed support cannot increase")
            supports.append(own[["step", "n", "selected"]].to_numpy())
        if any(not np.array_equal(supports[0], value) for value in supports[1:]):
            raise ValueError("metrics must share the same observed support")
    return table


def coverage(table: pd.DataFrame) -> pd.DataFrame:
    """Summarize initial and final support plus first loss for each policy cell."""
    rows = []
    for key, own in table[table.metric == "R"].groupby(KEY, sort=True):
        own = own.sort_values("step")
        initial = int(own.n.iloc[0])
        changed = own[own.n < initial]
        rows.append(
            dict(zip(KEY, key))
            | {
                "selected": int(own.selected.iloc[0]),
                "first_step": int(own.step.iloc[0]),
                "last_step": int(own.step.iloc[-1]),
                "time_points": len(own),
                "initial_n": initial,
                "last_n": int(own.n.iloc[-1]),
                "minimum_n": int(own.n.min()),
                "first_support_change": int(changed.step.iloc[0]) if len(changed) else None,
                "support_changed": bool(len(changed)),
            }
        )
    return pd.DataFrame(rows)


def native_time_ticks(endpoint: int) -> list[int]:
    """Choose native-round ticks without crowding the final observation."""
    if endpoint < 1:
        return [0]
    values = [0, 1, 4] if endpoint > 256 else [0, 1, 2, 4]
    values = [value for value in values if value <= endpoint]
    value, factor = (16, 4) if endpoint > 256 else (8, 2)
    while value <= endpoint:
        values.append(value)
        value *= factor
    if endpoint > 4 and endpoint / max(values[-1], 1) > 1.25:
        if endpoint > 256 and endpoint / values[-1] < 3:
            values[-1] = endpoint
        else:
            values.append(endpoint)
    return values


def limits(table: pd.DataFrame, metric: str, yscale: str = "linear") -> tuple[float, float]:
    """Include zero, means and complete input intervals in the linear display."""
    own = table[table.metric == metric]
    high = np.nanmax(np.r_[own["mean"].to_numpy(), own.high.to_numpy()])
    low = np.nanmin(np.r_[own["mean"].to_numpy(), own.low.to_numpy()])
    maximum = float(high) if high > 0 else 1.0
    return ((min(0.0, float(low)) - maximum * 0.02) if yscale == "linear" else 0.0), maximum * 1.07


def linear_core(table: pd.DataFrame, metric: str) -> float:
    """Set a symlog core to .001 times the largest first-eight-round cell mean."""
    own = table[(table.metric == metric) & (table.step < 8)]
    level = own.groupby(KEY)["mean"].mean().max()
    return max(float(level) * 0.001, np.finfo(float).tiny)


def draw(ax, table, metric, endpoint, ylim, *, detail=False, yscale="linear", linthresh=None):
    """Draw all observed values and run intervals; return support text/zero count.

    In the symlog display only interval lower tails are clipped at zero. Input
    means and intervals are never changed. Each policy can have its own end.
    """
    support, min_change, zero_count = [], None, 0
    for policy, (label, color) in POLICIES.items():
        own = table[(table.policy == policy) & (table.metric == metric)].sort_values("step")
        if own.empty:
            continue
        step, y, n = own.step.to_numpy(), own["mean"].to_numpy(), own.n.to_numpy()
        low, high = own.low.to_numpy(), own.high.to_numpy()
        if yscale == "symlog":
            low = np.maximum(low, 0.0)
        ax.plot(step, y, color=color, lw=1.45 if detail else 1.15, label=label)
        ax.fill_between(step, low, high, where=n > 1, color=color, alpha=0.15, linewidth=0)
        zero_count += int((y == 0).sum())
        support.append(f"{label[0]} {n[0]}->{n[-1]}")
        change = step[n < n[0]]
        if len(change):
            min_change = int(change[0]) if min_change is None else min(min_change, int(change[0]))
    if min_change is not None:
        ax.axvspan(min_change, endpoint, color="#999999", alpha=0.10, linewidth=0, zorder=-2)
        ax.axvline(min_change, color="#888888", lw=0.65, ls=":", zorder=-1)
    ax.set_xscale("symlog", linthresh=4, linscale=0.75, base=2)
    ax.set_xlim(0, max(endpoint, 1))
    ax.set_xticks(native_time_ticks(endpoint))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    if yscale == "symlog":
        ax.set_yscale("symlog", base=10, linscale=1, linthresh=linthresh)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color="#DDDDDD", lw=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8 if detail else 7.5)
    return "; ".join(support), zero_count
