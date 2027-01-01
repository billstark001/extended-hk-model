"""Matched relaxation and eligibility figures from authenticated analysis tables."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullLocator

from common.plotting.figures import save

from .figure_style import COLORS, list_figure_style, publication_style, save_list_figure

GRAY, BLUE, INK = COLORS[0], COLORS[2], "#272727"
POLICIES = {"Random": GRAY, "Opinion4": BLUE}
METHODS = {
    "micro": ("o", "-", "Microscopic"),
    "fixed": ("x", "--", "Fixed-grid"),
    "moving": ("+", "-.", "Moving-support"),
}
RULE = {"hk": "HK", "deffuant": "D"}


def _style(ax, title="", zero=False):
    ax.set_title(title, loc="left", pad=4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(alpha=0.18, lw=0.4)
    if zero:
        ax.axhline(0, color=GRAY, ls=":", lw=0.7)


def _point(ax, x, row, metric, method, color):
    value = row.get(metric)
    if value is None or not np.isfinite(value):
        return
    low, high = (row.get(metric + suffix) for suffix in ("_lo", "_hi"))
    if method == "micro" and all(v is not None and np.isfinite(v) for v in (low, high)):
        ax.vlines(x, low, high, lw=0.75, color=color)
    ax.plot(x, value, ls="", marker=METHODS[method][0], ms=3.3, mew=0.7, color=color)


def _unique(rows, keys):
    lookup = {tuple(row[k] for k in keys): row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("ambiguous relaxation cohorts at the selected coordinates")
    return lookup


def _delays(ax, cases, factors, methods, scan):
    labels: list[str] = []
    for rule in dict.fromkeys(rule for rule, _ in cases):
        for model in ("scan", "micro") if scan else methods:
            row = factors[rule, model]
            values = row["log_node"], row["log_edge"]
            x = len(labels)
            labels.append(
                RULE[rule] + "\n" + {"micro": "Mic.", "fixed": "Fix.", "moving": "Mov.", "scan": "Scan"}[model]
            )
            # Separate the two intervals so the connector cannot conceal either half.
            xs = (x - 0.09, x + 0.09) if model == "micro" else (x, x)
            ax.plot(xs, values, lw=0.8, color=BLUE, zorder=1)
            for pos, key, y, marker, fill in zip(xs, ("log_node", "log_edge"), values, ("o", "s"), (BLUE, "white")):
                if model == "micro" and row.get(key + "_lo") is not None:
                    ends = row[key + "_lo"], row[key + "_hi"]
                    ax.vlines(pos, *ends, color=INK, lw=0.65)
                    ax.plot([pos, pos], ends, ls="", marker="_", ms=3.2, color=INK)
                ax.plot(pos, y, marker=marker, ms=3.7, mec=BLUE, mfc=fill, zorder=3)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_ylabel("Log Opinion4 / Random factor")
    ax.margins(y=0.22)
    handles = [
        Line2D([], [], marker=m, ls="", color=BLUE, mfc=fill, label=k)
        for m, fill, k in (("o", BLUE, "Node"), ("s", "white", "Edge"))
    ]
    ax.legend(
        handles=handles, loc="upper center", ncol=2, frameon=False, borderpad=0, handletextpad=0.1, columnspacing=0.6
    )
    _style(ax, "(a) Relative delay")


def _matched(rows, protocol, data, epsilon):
    changes = _unique(rows("relaxation_contrasts"), ("dynamics", "initial", "model"))
    clocks = _unique(rows("relaxation_clocks"), ("dynamics", "initial", "model", "rec"))
    errors = [row for row in rows("relaxation_area_errors") if row["rec"] == "Opinion4"]
    cases = sorted({(r, i) for r, i, m in changes if m == "micro"}, key=lambda key: (key[0] != "hk", key[1]))
    methods = [m for m in METHODS if any(key[-1] == m for key in changes)]
    if not cases or not errors or len(methods) < 2:
        raise ValueError("matched relaxation requires microscopic and predicted policy contrasts with area errors")
    if any({(r, i) for r, i, m in changes if m == method} != set(cases) for method in methods) or any(
        (r, i, m, rec) not in clocks for r, i in cases for m in methods for rec in POLICIES
    ):
        raise ValueError("incomplete matched comparison at the selected initial states")
    factors = _unique(rows("relaxation_factors"), ("dynamics", "model"))
    if len({initial for _, initial in cases}) == 1:
        factors.update({(rule, model): row for (rule, _, model), row in changes.items()})
    scan = all((rule, "scan") in factors for rule, _ in cases)
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.55))
    fig.subplots_adjust(left=0.083, right=0.98, bottom=0.17, top=0.94, wspace=0.42, hspace=0.52)
    a, b, c, d, e, f = axes.flat
    split = d.get_subplotspec().subgridspec(2, 1, hspace=0.22)
    d.remove()
    upper, lower = (fig.add_subplot(split[h, 0]) for h in (0, 1))
    _delays(a, cases, factors, methods, scan)
    offsets = np.arange(len(methods)) * 0.24 - (len(methods) - 1) * 0.12
    for j, (rule, initial) in enumerate(cases):
        for method, off in zip(methods, offsets):
            _point(b, j + off, changes[rule, initial, method], "drop", method, BLUE)
            for rec, color in POLICIES.items():
                clock = clocks[rule, initial, method, rec]
                _point(c, j + off, clock, "w", method, color)
                _point(upper if rec == "Opinion4" else lower, j + off, clock, "gap", method, color)
    labels = [f"{RULE[r]}\n{i:g}" for r, i in cases]
    for ax in (b, c, upper, lower):
        ax.set_xticks(range(len(cases)), labels if ax is not upper else [])
        ax.set_xlim(-0.5, len(cases) - 0.5)
        ax.margins(y=0.12)
        if ax in (upper, lower):
            ax.yaxis.set_major_locator(MaxNLocator(3))
    b.set_ylabel(r"$\Delta_{\rm Rnd}-\Delta_{\rm O4}$")
    c.set_ylabel(r"$\lambda_{\rm rw}$")
    lower.set_ylabel(r"$\widehat\mu_M-\widehat\mu_R$", y=1.1)
    _style(b, "(b) Matched log-ratio drop")
    _style(c, "(c) Replacement share")
    _style(upper, "(d) Timing by recommendation")
    _style(lower, zero=True)

    # Fix the two diagnostic examples before examining errors. Subset plots
    # label any fallback explicitly by its actual rule and initial state.
    def example(initial):
        return next((c for c in cases if c == ("deffuant", initial)), cases[0])

    rule, initial = example(1)
    for method, off in zip(methods, offsets):
        for j, key in enumerate(("share", "timing_R", "timing_M", "remainder", "d_edge")):
            _point(e, j + off, changes[rule, initial, method], key, method, BLUE if j == 4 else INK)
    e.set_xticks(range(5), [r"$C_\lambda$", r"$C_R$", r"$C_M$", "Tail", "Net"])
    e.axvline(3.5, color=".82", lw=0.5)
    e.set_ylabel(r"Contribution to $\delta_{\rm rec}\widehat\Theta_E$")
    _style(e, f"(e) Edge-time change, {RULE[rule]}/{initial:g}", zero=True)
    rule, initial = example(0)
    for method in methods:
        if method == "micro":
            continue
        selected = sorted(
            (v for v in errors if (v["dynamics"], v["initial"], v["model"]) == (rule, initial, method)),
            key=lambda v: v["tau"],
        )
        if not selected or len({v["tau"] for v in selected}) != len(selected):
            raise ValueError("missing or ambiguous cumulative node-area errors")
        f.plot([v["tau"] for v in selected], [v["rho_error"] for v in selected], ls=METHODS[method][1], color=BLUE)
    end, late = protocol["horizon"], protocol["late"]
    f.axvline(late, color=GRAY, ls=":", lw=0.7)
    f.annotate(
        rf"$\tau={late:g}$",
        (late, 0.03),
        xycoords=("data", "axes fraction"),
        xytext=(-4, 0),
        textcoords="offset points",
        ha="right",
        color=GRAY,
        fontsize=7,
    )
    f.set_xscale("symlog", linthresh=1, linscale=0.75)
    ticks = [v for v in (0, 1, 10, 100) if v < end] + [end]
    f.set_xticks(ticks, [f"{t:g}" for t in ticks])
    f.xaxis.set_minor_locator(NullLocator())
    f.set(xlim=(0, end), xlabel=r"Scaled time $\tau$", ylabel="Cumulative node-time error")
    _style(f, f"(f) Opinion4, {RULE[rule]}/{initial:g}", zero=True)
    handles = [Line2D([], [], color=c, lw=1.2, label=k) for k, c in POLICIES.items()]
    handles += [
        Line2D([], [], color=INK, marker=mk, ls=ls, label=name) for mk, ls, name in (METHODS[m] for m in methods)
    ]
    fig.legend(handles=handles, loc="lower center", frameon=False, ncol=len(handles), columnspacing=1.5)
    comparison = (
        "The independent uniform scan uses each observed endpoint. "
        if scan
        else "Mic., Fix. and Mov. denote microscopic, fixed-grid and moving-support results. "
    )
    level = data.plan["analysis_protocol"].get("confidence_level")
    confidence = "" if level is None else f"{level:.0%} "
    caption = (
        f"Matched relaxation at epsilon={epsilon:g}. (a) Log Opinion4/Random factors, averaged equally over initial "
        f"states within each update rule. {comparison}(b) Change in log edge-to-node time ratio, Random minus Opinion4. "
        f"(c,d) Replacement share and signed centroid gap through tau={protocol['cutoff']:g}. The upper and lower "
        "parts of (d) use separate scales for Opinion4 and Random. Positive gaps place replacement first. "
        "(e) Contributions to the edge-time change, Opinion4 minus Random. The net includes the reference correction. "
        "(f) Cumulative predicted minus microscopic normalized node area. D denotes Deffuant. "
        f"Matched clocks use each curve's terminal median through tau={end:g}, holding confirmed early stops at their "
        f"last value. Microscopic means include all processes. Bars show {confidence}conditional process-bootstrap "
        "intervals. Missing points indicate undefined estimates."
    )
    return fig, caption


def _histories(rows, fields, *, expected):
    if not rows or any(row["conditions"] != expected for row in rows):
        raise ValueError("incomplete eligibility comparison")
    times = _unique(rows, ("tau",))
    tau = sorted(v[0] for v in times)
    return tau, {key: [times[t,][key] for t in tau] for key in fields}


def _eligibility(rows, protocol, epsilon):
    observations, errors = rows("eligibility_means"), rows("forward_means")
    styles: dict[str, dict[str, Any]] = {
        "actual": dict(color="#22242b", marker="o", ms=1.65, lw=1.0, markevery=(3, 7)),
        "moving": dict(color="#1367a4", lw=1.2),
        "edge_stock": dict(color="#c3540a", lw=1.06, ls=(0, (3, 1.6))),
        "receiver": dict(color="#008363", lw=1.12, ls=(0, (1.2, 1.25))),
    }
    names = ("Observed lists", "Finite lists", "Edge-stock cap", "Receiver cap")
    shade = "#e1e2e7"
    end = protocol["short"]
    matched = {(r["dynamics"], r["initial"]) for r in rows("eligibility_curves")}
    cases = {(rule, i, rec) for rule, i in matched for rec in POLICIES}
    observed, predicted = {}, {}
    midpoints: list[float] = []
    times: list[float] = []
    for rec in POLICIES:
        tau, values = _histories(
            [v for v in observations if v["rec"] == rec],
            ("conservative_bound", "actual", "finite", "edge_stock"),
            expected=len(matched),
        )
        if midpoints and tau != midpoints:
            raise ValueError("eligibility observations must share interval midpoints")
        midpoints = tau
        observed[rec] = values
    for model in ("moving", "edge_stock", "receiver"):
        tau, values = _histories([v for v in errors if v["model"] == model], ("loss", "edge"), expected=len(cases))
        if tau[0] != 0 or not np.isclose(tau[-1], end) or (times and tau != times):
            raise ValueError("incomplete forward-error window")
        times = tau
        predicted[model] = values
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.86))
    fig.subplots_adjust(left=0.061, right=0.985, bottom=0.32, top=0.89, wspace=0.445)
    for ax, (rec, label) in zip(axes, (("Random", "(a)"), ("Opinion4", "(b)"))):
        tau, values = midpoints, observed[rec]
        ax.fill_between(tau, np.minimum(1, values["conservative_bound"]), 1, color=shade, lw=0, zorder=-5)
        ax.plot(tau, values["edge_stock"], **styles["edge_stock"])
        ax.plot(tau, values["finite"], **styles["moving"])
        ax.plot(tau, values["actual"], **styles["actual"])
        ax.set(ylim=(-0.025, 1.025), yticks=[0, 0.25, 0.5, 0.75, 1], yticklabels=["0", ".25", ".5", ".75", "1"])
        ax.set_title(f"{label} {rec}", loc="left")
    axes[0].set_ylabel("Eligible fraction")
    for model in ("edge_stock", "receiver", "moving"):
        values = predicted[model]
        for ax, key in zip(axes[2:], ("loss", "edge")):
            ax.plot(times, values[key], **styles[model])
    for ax, title in zip(axes[2:], ("(c) Rewiring loss", "(d) Edge energy")):
        ax.set_ylabel("Signed error (%)")
        ax.set_title(title, loc="left")
        ax.axhline(0, color="#6b7076", lw=0.47, zorder=1)
    for ax in axes:
        ax.grid(True, lw=0.34, alpha=0.48, color="#bcbcbc")
        ax.set(xlim=(0, end), xlabel=r"Scaled time $\tau$")
        ax.set_xticks(protocol["windows"], [f"{v:g}" for v in protocol["windows"]])
    handles: list[Line2D | Patch] = [Line2D([], [], **style, label=name) for style, name in zip(styles.values(), names)]
    handles.append(Patch(facecolor=shade, label="Infeasible"))
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 0.061),
        ncol=len(handles),
        handletextpad=0.45,
        columnspacing=1.24,
    )
    caption = (
        f"Rewiring eligibility at epsilon={epsilon:g} through tau={end:g}. (a,b) Eligible fractions before acceptance "
        "on each policy's observed microscopic states. Shading excludes fractions above the mean neighbor "
        "availability divided by its value at discordance 1/k_N. (c,d) Errors of independent forward predictions in cumulative "
        "rewiring loss and remaining edge energy. Predictions minus conditional microscopic means are scaled by "
        f"initial microscopic edge energy before averaging equally over {len(cases)} conditions. "
        "All three variants use moving supports and differ only in rewiring eligibility."
    )
    return fig, caption


def select_comparison(data, parameters):
    """Require both policies for every selected state, even when one has no completed tasks."""
    selected = dict(parameters)
    if not data.has("relaxation_coverage"):
        return selected, set()
    rows = [row for row in data.rows("relaxation_coverage", None) if all(row.get(k) == v for k, v in selected.items())]
    if not rows:
        return selected, set()
    radii = {row["epsilon"] for row in rows}
    selected["epsilon"] = 0.4 if 0.4 in radii else min(radii)
    rows = [row for row in rows if row["epsilon"] == selected["epsilon"]]
    # Pooled curves are indexed by initial number. Never silently substitute
    # another network with the same number when resolving a hash selector.
    if "initial_hash" in selected:
        identities = {(row["population"], row["initial"]) for row in rows}
        if len(identities) != 1:
            return selected, set()
        selected["population"], selected["initial"] = identities.pop()
        del selected["initial_hash"]
    conditions: dict[tuple, set] = {}
    for row in rows:
        case = row["population"], row["dynamics"], row["initial"]
        present = conditions.setdefault(case, set())
        if row["planned"] == row["completed"]:
            present.add((row["rec"], row["model"]))
    complete = set.intersection(*conditions.values())
    return selected, {model for _, model in complete if all((rec, model) in complete for rec in POLICIES)}


def render(data, output, layout, selected, methods):
    """Render one independent publication layout from the selected analysis tables."""
    protocol = data.plan["analysis_protocol"]["relaxation"]

    def rows(name):
        filters = dict(selected)
        if name in ("eligibility_means", "forward_means"):
            filters.setdefault("dynamics", None)
            filters.setdefault("initial", None)
        result = []
        for row in data.rows(name, None):
            # For a single initial state use its own contrast. The uniform
            # scan remains an independent reference under that selection.
            if layout == "matched_relaxation" and row["model"] not in methods and row["model"] != "scan":
                continue
            if all(row.get(k) == v or (k == "initial" and row.get("model") == "scan") for k, v in filters.items()):
                result.append(row)
        return result

    style = {**list_figure_style(), "axes.labelpad": 1.7} if layout == "rewiring_eligibility" else publication_style()
    with plt.rc_context(style):
        if layout == "matched_relaxation":
            fig, caption = _matched(rows, protocol, data, selected["epsilon"])
            save(fig, Path(output) / layout)
        elif layout == "rewiring_eligibility":
            fig, caption = _eligibility(rows, protocol, selected["epsilon"])
            save_list_figure(fig, Path(output) / layout)
        else:
            raise ValueError(f"unknown relaxation layout {layout}")
    if protocol["smoke"]:
        caption = "Software smoke test only. " + caption
    (Path(output) / (layout + ".txt")).write_text(caption + "\n", encoding="utf-8")
    return {
        "files": [layout + suffix for suffix in (".pdf", ".png", ".txt")],
        "parameters": selected,
        "caption": caption,
    }
