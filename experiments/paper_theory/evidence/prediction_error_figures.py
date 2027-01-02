"""Mesoscopic prediction errors in the matched four-state and confidence-radius studies."""

from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator

from common.plotting.files import save_figure
from theory.relaxation import analysis_grid

from .figure_style import COLORS, RULES, publication_style
from .selected_figures import response_data
from .solver_observations import METHOD_KEYS, method_identity

STATES = range(4)
METHODS = ("fixed", "moving")
RADII = (0.2, 0.4, 0.8)
GRAY, BLUE, RED, INK = COLORS[0], COLORS[2], COLORS[4], "#232323"
STATE_COLORS = ("#0072b2", "#d55e00", "#009e73", "#a65d90")
STYLES = ("-", (0, (3, 1.65)))
COMPONENTS = {
    "share": ("#985984", r"Share $C_\lambda$"),
    "timing_R": (BLUE, r"Timing $C_R$"),
    "timing_M": ("#009472", r"Timing $C_M$"),
    "ref": ("#95b6cf", "Reference"),
}


def _key(row):
    return row["dynamics"], row["initial"], row["model"]


def _edge_errors(rows):
    """Compare the full-window contrast for each prediction to its own microscopic condition."""
    changes = {_key(row): row for row in rows}
    if len(changes) != len(rows) or set(changes) != set(product(RULES, STATES, ("micro", *METHODS))):
        raise ValueError("prediction errors require one full contrast per rule, initial state and method")
    for row in rows:
        total = sum(row[name] for name in COMPONENTS)
        if row["remainder"] != 0 or not np.isfinite(total) or not np.isclose(total, row["d_edge"], rtol=0, atol=1e-9):
            raise ValueError("full-window edge contrast must balance including the reference and have no tail")
    errors = {}
    for key in product(RULES, STATES, METHODS):
        rule, state, _ = key
        pred, micro = changes[key], changes[rule, state, "micro"]
        errors[key] = {name: pred[name] - micro[name] for name in (*COMPONENTS, "d_edge")}
    return errors


def _node_errors(rows, grid):
    """Keep the complete grid for validation. The shorter display window is applied only at plotting."""
    grouped = defaultdict(list)
    for row in rows:
        if row["rec"] == "Opinion4":
            grouped[_key(row)].append((row["tau"], row["rho_error"]))
    if set(grouped) != set(product(RULES, STATES, METHODS)):
        raise ValueError("incomplete Opinion4 cumulative node error series")
    curves = {}
    for key, series in grouped.items():
        tau, values = np.asarray(sorted(series)).T
        if not np.array_equal(grid, tau) or not np.isfinite(values).all():
            raise ValueError("cumulative node errors must cover the complete finite analysis grid")
        curves[key] = values
    return curves


def _inputs(data, benchmark, selected):
    def rows(name):
        return [row for row in data.rows(name, None) if all(row.get(k) == v for k, v in selected.items())]

    protocol = data.plan["analysis_protocol"]["relaxation"]
    horizon = protocol["horizon"]
    runs = [r for r in rows("relaxation_runs") if r["model"] in ("micro", *METHODS)]
    counts = Counter((*_key(r), r["rec"]) for r in runs)
    cases = product(RULES, STATES, ("micro", *METHODS), ("Random", "Opinion4"))
    if counts != {key: 8 if key[2] == "micro" else 1 for key in cases}:
        raise ValueError("prediction errors require four states, eight processes and both predictions per policy")
    if horizon < 100 or any(r["maximum_tau"] != horizon or r["opinion_tolerance"] != r["epsilon"] for r in runs):
        raise ValueError("prediction errors require a common long window and R=epsilon")
    # The observation cadence differs between studies. Match the physical coordinates and moving closure,
    # leaving the confidence radius and its matched recommendation tolerance free in the second study.
    physical = ("population", "ratio", "alpha", "degree", "recommendations", "dt")
    params = {k: runs[0][k] for k in physical}
    params.update(bins=241, quadrature=33)
    if any(any(r[k] != v for k, v in params.items()) or r["epsilon"] != 0.4 for r in runs):
        raise ValueError("prediction errors require a single matched cohort at epsilon=0.4, B=241 and Q=33")
    task_params = {task["id"]: task["parameters"] for task in data.plan["tasks"]}
    methods = {method_identity(task_params[r["id"]]) for r in runs if r["model"] == "moving"}
    if len(methods) != 1 or next(iter(methods))[0] != "measure_moving":
        raise ValueError("prediction errors require one moving-support closure")
    params.update(zip(METHOD_KEYS, methods.pop(), strict=True))
    params.update(horizon=horizon)
    tables = {k: benchmark.rows(k, None) for k in ("conditional_means", "conditional_energy_gaps")}
    factors, gaps, metadata = response_data(tables, parameters=params)
    expected = {
        "confidence_radii": list(RADII),
        "dynamics_present": list(RULES),
        "initial_states": [0, 1],
        "recommendation_laws": [["random", 1], ["opinion_random", 4], ["structure_random_l0", 4]],
        "process_counts": [8],
        "opinion_tolerance_relation": "R=epsilon",
        "comparison_horizons_tau": [horizon],
    }
    if any(metadata[k] != v for k, v in expected.items()) or any(r["confidence_level"] != 0.95 for r in gaps):
        raise ValueError("expected the two-state moving-support comparison at all three confidence radii")
    grid = analysis_grid(horizon, params["alpha"], protocol["interval"])
    edges = _edge_errors(rows("relaxation_full_contrasts"))
    nodes = _node_errors(rows("relaxation_area_errors"), grid)
    capped = sum(r["stop_reason"] == "max_steps" for r in runs if r["model"] in METHODS)
    return grid, nodes, edges, factors, gaps, metadata, capped


def _axes(fig, lower):
    y, height = (0.142, 0.296) if lower else (0.642, 0.304)
    titles = (
        ("Node energy gap", "Node time factor", "Edge energy gap", "Edge time factor")
        if lower
        else ("HK / Node error", "Deffuant / Node error", "HK / Edge error", "Deffuant / Edge error")
    )
    axes = []
    for x, w, label, title in zip((0.074, 0.315, 0.563, 0.804), (0.181, 0.18) * 2, "efgh" if lower else "abcd", titles):
        ax = fig.add_axes([x, y, w, height])
        ax.set_title(f"({label}) {title}", loc="left", pad=4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(True, alpha=0.18, lw=0.4)
        ax.tick_params(which="major", length=2.75, pad=2.25)
        axes.append(ax)
    return axes


def _node_panel(ax, rule, grid, nodes, limits):
    ax.set_xscale("symlog", linthresh=5, linscale=0.147)
    ax.set(xlim=(0, 100), ylim=limits, xlabel=r"Scaled time $\tau$", ylabel="Cumulative node error")
    ax.set_xticks([0, 5, 10, 20, 50, 100], ["0", "5", "10", "20", "50", "100"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([-8, -6, -4, -2, 0, 2])
    ax.axhline(0, color=GRAY, ls=":", lw=0.72, zorder=1)
    ax.axvline(20, ls=":", lw=0.66, color=".45")
    visible = grid <= 100
    for state, method in product(STATES, METHODS):
        values = nodes[rule, state, method]
        ax.plot(grid[visible], values[visible], color=STATE_COLORS[state], ls=STYLES[METHODS.index(method)], lw=0.87)


def _edge_panel(ax, rule, edges, limits):
    ax.set(
        xlim=limits, ylim=(3.49, -0.49), yticks=list(STATES), ylabel="Initial state", xlabel="Edge-time contrast error"
    )
    ax.set_xticks([-0.5, 0, 0.5], ["−0.5", "0", "0.5"])
    ax.axvline(0, ls=":", lw=0.67, color=GRAY, zorder=1)
    ax.grid(False, axis="y")
    for y in (0.5, 1.5, 2.5):
        ax.axhline(y, lw=0.39, color=".86", zorder=-1)
    for state, method in product(STATES, METHODS):
        error = edges[rule, state, method]
        y = state + (-0.195 if method == "fixed" else 0.195)
        left = right = 0.0
        for name, (color, _) in COMPONENTS.items():
            v = error[name]
            ax.barh(y, v, height=0.325, left=left if v < 0 else right, color=color, zorder=2)
            left += min(v, 0)
            right += max(v, 0)
        face = INK if method == "fixed" else "white"
        ax.plot(error["d_edge"], y, "D", ms=3.32, mfc=face, mec=INK, mew=0.59, zorder=3)


def _benchmark_panels(ax, bb, channel, gaps, factors, gap_limits):
    for panel in (ax, bb):
        panel.set(xlim=(-0.48, 2.48), xlabel=r"Confidence radius $\epsilon$")
        panel.set_xticks(range(3), [f"{eps:g}".removeprefix("0") for eps in RADII])
    ax.set(yscale="log", ylim=gap_limits, ylabel="Mean energy gap (%)")
    ax.set_yticks([1e-3, 1e-2, 0.1, 1, 10])
    ax.yaxis.set_minor_locator(NullLocator())
    low, high, ticks = (0.25, 11.12, [1, 3, 6, 9]) if channel == "node" else (0.887, 1.71, [1, 1.2, 1.4, 1.6])
    margin = 0.04 * (high - low)
    bb.set(ylabel="Opinion4 / Random", yticks=ticks)
    bb.axhline(1, color=GRAY, lw=0.68, ls=":")
    for col, eps in enumerate(RADII):
        rows = [r for r in gaps if r["channel"] == channel and r["epsilon"] == eps]
        rows.sort(key=lambda r: (RULES.index(r["dynamics"]), r["initial"], r["recommender"]))
        xs = np.linspace(-0.343, 0.167, len(rows)) + col
        lo, mid, hi = 100 * np.array([[r[k] for k in ("lower", "relative_mean_absolute_gap", "upper")] for r in rows]).T
        ax.vlines(xs, lo, hi, lw=0.49, color=".7", zorder=2)
        ax.scatter(xs, mid, c=".45", s=3.24, lw=0, zorder=3)
        ax.plot([col + 0.311] * 2, [mid.min(), mid.max()], "_-", color=".19", lw=0.95, ms=4.4, mew=0.8, zorder=5)
        pairs = [r for r in factors if r["epsilon"] == eps and r["channel"] == channel]
        pairs.sort(key=lambda r: (RULES.index(r["dynamics"]), r["initial"]))
        for offset, row in zip((-0.287, -0.106, 0.106, 0.287), pairs, strict=True):
            x = col + offset
            color = BLUE if row["dynamics"] == "hk" else RED
            a, b = row["microscopic_factor"], row["map_factor"]
            if not np.isfinite([a, b]).all():
                raise ValueError("time factors must be finite")
            low, high = min(low, min(a, b) - margin), max(high, max(a, b) + margin)
            bb.plot([x - 0.037, x + 0.037], [a, b], color=color, lw=0.49, alpha=0.6, zorder=3)
            bb.plot(x - 0.037, a, ("o", "s")[int(row["initial"])], ms=3.08, color=color, mew=0.28, zorder=4)
            bb.plot(x + 0.037, b, "x", ms=3.3, color=color, mew=0.69, zorder=4)
    bb.set_ylim(low, high)


def _legends(fig):
    states = [Line2D([], [], color=c, lw=1.14, label=f"State {i}") for i, c in enumerate(STATE_COLORS)]
    states += [
        Line2D([], [], color=INK, ls=style, lw=0.87, label=label)
        for style, label in zip(STYLES, ("Fixed grid", "Moving support"))
    ]
    terms: list[Patch | Line2D] = [Patch(fc=color, label=text) for color, text in COMPONENTS.values()]
    terms += [
        Line2D([], [], color=INK, ls="", marker="D", ms=3.2, mfc=face, label=label)
        for face, label in ((INK, "Fixed net"), ("white", "Moving net"))
    ]
    for handles, x, spacing, length in ((states, 0.269, 0.94, 1.8), (terms, 0.759, 1.03, 1.12)):
        fig.legend(
            handles=[handles[i] for i in (0, 2, 1, 3, 4, 5)],
            ncol=3,
            bbox_to_anchor=(x, 0.518),
            columnspacing=spacing,
            handlelength=length,
            labelspacing=0.38,
        )
    keys = [Line2D([], [], color=c, label=rule, lw=1.05) for c, rule in ((BLUE, "HK"), (RED, "Deffuant"))]
    keys += [
        Line2D([], [], color=GRAY, label=label, ls="", marker=marker, ms=3.15)
        for marker, label in (("o", "Initial 0"), ("s", "Initial 1"), ("x", "Moving support"))
    ]
    fig.legend(handles=keys, ncol=5, bbox_to_anchor=(0.5, 0.028), columnspacing=1.5, handlelength=1.63)


def _draw(fig, grid, nodes, edges, factors, gaps):
    values = np.array(list(nodes.values()))[:, grid <= 100]
    node_limits = min(-9.45, values.min() - 0.2), max(2.15, values.max() + 0.2)
    parts = np.array([[r[k] for k in COMPONENTS] for r in edges.values()])
    left, right = np.minimum(parts, 0).sum(axis=1).min(), np.maximum(parts, 0).sum(axis=1).max()
    edge_limits = min(-0.55, left - 0.04), max(0.78, right + 0.04)
    errors = 100 * np.array(
        [[r[k] for k in ("lower", "relative_mean_absolute_gap", "upper")] for r in gaps], dtype=float
    )
    if not np.isfinite(errors).all() or errors.min() <= 0:
        raise ValueError("logarithmic energy-gap panels require positive finite estimates and intervals")
    gap_limits = min(0.00047, errors.min() / 1.2), max(71, errors.max() * 1.2)
    top, lower = _axes(fig, False), _axes(fig, True)
    for i, rule in enumerate(RULES):
        _node_panel(top[i], rule, grid, nodes, node_limits)
        _edge_panel(top[i + 2], rule, edges, edge_limits)
    for i, channel in enumerate(("node", "edge")):
        _benchmark_panels(lower[2 * i], lower[2 * i + 1], channel, gaps, factors, gap_limits)
    _legends(fig)


def render(data, benchmark, output, selected):
    """Render the two studies together without pooling their distinct sets of initial states."""
    grid, nodes, edges, factors, gaps, metadata, capped = _inputs(data, benchmark, selected)
    params = metadata["parameters"]
    caption = (
        f"Mesoscopic predictions against conditional microscopic means at N = {params['population']:g} "
        f"and r = {params['ratio']:g}. Each condition uses eight microscopic processes per initial state. "
        "(a–d) Four initial states at epsilon = 0.4. Signed errors subtract the microscopic estimate from the prediction. "
        "(a,b) Cumulative node relaxation-time errors under Opinion4. The time axis is linear to tau = 5 and "
        "logarithmic to 100. Vertical dotted lines mark tau = 20. Only the display is truncated. "
        f"Full-window estimates use tau = {grid[-1]:g}, holding confirmed early stops at their final values. "
        f"{capped} of 32 predictions reached the horizon before joint convergence. "
        "(c,d) Errors in the Opinion4 minus Random change in edge relaxation time, in scaled time units. "
        "Within each state, the upper bar shows the fixed grid and the lower bar the moving support. "
        "The replacement share and two timing terms use signed losses over the full window, leaving no tail term. "
        "Diamonds include all three signed terms and the terminal-reference correction. "
        "(e–h) Two initial states at three confidence radii in the moving-support comparison. "
        "(e,g) Time-integrated absolute raw-energy gaps divided by the window length and initial microscopic "
        "mean energy, in percent on logarithmic axes. Gray dots and thin lines show estimates and conditional "
        "95% whole-process bootstrap intervals. Dark capped lines span the 12 estimates per radius across HK "
        "and Deffuant, Random, Opinion4 and Structure4, and two initial states. "
        "(f,h) Opinion4/Random relaxation-time factors using each curve's own terminal reference. Circles and "
        "squares mark microscopic estimates. Crosses mark matched predictions. Lines pair the two, and the dotted line marks unity."
    )
    stem = Path(output) / "prediction_errors"
    stem.parent.mkdir(parents=True, exist_ok=True)
    style = {
        **publication_style(),
        "axes.labelpad": 2,
        "legend.loc": "center",
        "legend.frameon": False,
        "legend.borderaxespad": 0,
        "legend.borderpad": 0,
        "legend.handletextpad": 0.46,
        "savefig.bbox": None,
    }
    with plt.rc_context(style):
        fig = plt.figure(figsize=(7.1, 4.62))
        try:
            _draw(fig, grid, nodes, edges, factors, gaps)
            save_figure(fig, stem.with_suffix(".pdf"), metadata={"CreationDate": None})
            save_figure(fig, stem.with_suffix(".png"), dpi=260)
        finally:
            plt.close(fig)
    stem.with_suffix(".txt").write_text(caption + "\n", encoding="utf-8")
    return {
        "files": [stem.name + suffix for suffix in (".pdf", ".png", ".txt")],
        "parameters": selected,
        "caption": caption,
        "benchmark": metadata,
        "decomposition_cutoff_tau": float(grid[-1]),
        "maximum_absolute_reference_error": max(abs(r["ref"]) for r in edges.values()),
        "unconverged_predictions": capped,
    }
