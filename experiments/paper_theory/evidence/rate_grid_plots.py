"""Publication plots for selected rate and grid studies, without batch rules."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

from common.io.json import fingerprint

from .figure_style import COLORS, LABELS, RULES, publication_style
from .protocol import KERNELS

METHOD_FIELDS = (
    "opinion_method", "moving_representation_version", "moving_supports_per_bin",
    "moving_hk_closure", "moving_structure_mode",
)
COHORT_FIELDS = (
    "bins", "quadrature", "dt", "alpha", "ratio", "population", "degree", "recommendations",
    "opinion_tolerance", "horizon", "record_tau", "initial_specification", "request_specification",
    *METHOD_FIELDS,
)
PEAK_MARKERS = ((1, "o", "1 peak"), (2, "s", "2 peaks"), (3, "^", "3+ peaks"))
AGREEMENTS = (("same_peaks", "Same peak count"), ("different_peaks", "Different peak counts"),
              ("unknown", "Peak count unavailable"))


def truth(value):
    return value is True or str(value).lower() == "true"


def field(row, name):
    if name == "opinion_method":
        return row.get(name, "measure")
    if name.startswith("moving_") and row.get("opinion_method", "measure") != "measure_moving":
        return ""
    return row.get(name, "")


def select_plot_cohort(rows, parameters=None, *, varying=(), context="plot"):
    """Select one scientific cohort; ambiguous unselected configurations fail."""
    rows = list(rows)
    requested = dict(parameters or {})
    for key, value in requested.items():
        rows = [row for row in rows if field(row, key) == value]
    defaults = {"opinion_method": "measure_moving", "moving_representation_version": "moving_moment_v1",
                "bins": 241, "alpha": .02, "quadrature": 33, "dt": 1.0}
    for key, preferred in defaults.items():
        if key in varying or key in requested:
            continue
        values = {field(row, key) for row in rows}
        if len(values) > 1 and preferred in values:
            rows = [row for row in rows if field(row, key) == preferred]
    if not rows:
        raise ValueError(f"{context}: no observations match the selected parameters")
    # Explicit choices apply to every table used by a figure, including axes
    # such as ratio/alpha and categorical fields outside COHORT_FIELDS.
    chosen = dict(requested)
    for key in COHORT_FIELDS:
        if key in varying:
            continue
        values = {field(row, key) for row in rows}
        if len(values) > 1:
            raise ValueError(f"{context}: select {key} explicitly; several scientific configurations remain")
        chosen[key] = next(iter(values))
    return rows, chosen


def peak_marker(row):
    value = row.get("terminal_peak_count", "")
    if value in (None, ""):
        return "X"
    count = float(value)
    if not np.isfinite(count) or count < 1 or count != int(count):
        return "X"
    return "o" if count == 1 else "s" if count == 2 else "^"


def peak_legend(*, unknown=True):
    handles = [Line2D([], [], color=".3", ls="", marker=marker, label=label)
               for _, marker, label in PEAK_MARKERS]
    if unknown:
        handles.append(Line2D([], [], color=".3", ls="", marker="X", label="Peak count unavailable"))
    return handles


def peak_agreement(row):
    value = row.get("peak_agreement", "unknown")
    if value in (None, "") or isinstance(value, float) and not np.isfinite(value):
        return "unknown"
    if value not in {name for name, _ in AGREEMENTS}:
        raise ValueError("numerical controls: invalid peak-agreement category")
    return value


def decorate(axes):
    for index, ax in enumerate(np.asarray(axes, dtype=object).flat):
        title = ax.get_title()
        ax.set_title("")
        ax.set_title(f"({chr(97 + index)}) {title}", loc="left", pad=4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.14, lw=.4)
        ax.set_axisbelow(True)
        if ax.get_xscale() == "log":
            ax.xaxis.set_minor_formatter(NullFormatter())


def cohort_label(chosen):
    method = chosen.get("opinion_method", "measure")
    if method == "measure_moving":
        method += "/" + str(chosen.get("moving_representation_version", ""))
    return f"{method}; B={chosen.get('bins')}, Q={chosen.get('quadrature')}, dt={chosen.get('dt')}"


def kernel_label(rec, exponent):
    return LABELS[KERNELS.index((rec, exponent))] if (rec, exponent) in KERNELS else f"{rec}({exponent:g})"


def draw_scaling(data, *, parameters=None):
    """Compare the observed alpha range inside one selected solver/grid cohort."""
    tasks = [task for task in data.plan["tasks"] if task["kind"] == "measure" and "scaling" in task["roles"]
             and (task["id"] in data.bundle.manifest["records"])]
    rows, chosen = select_plot_cohort([
        {**task["parameters"], "id": task["id"], "initial_specification": fingerprint({
            key: value for key, value in task.get("request_options", {}).items() if key.startswith("initial_")
        })} for task in tasks], parameters,
                                      varying=("alpha", "ratio", "request_specification"), context="scaling")
    selected_ids = {row["id"] for row in rows}
    selected = [task for task in tasks if task["id"] in selected_ids]
    cases = {task["id"]: data.bundle.case(task, fields=False) for task in selected}
    alphas = sorted({case["alpha"] for case in cases.values()})
    if len(alphas) < 2:
        raise ValueError("scaling needs at least two selected alpha values")
    epsilons = sorted({case["epsilon"] for case in cases.values()})
    colors = ("#0072b2", "#d55e00", "#009e73", "#cc79a7")
    comparisons = [row for row in data.rows("scaling.csv", None)
                   if all(field(row, key) == value for key, value in chosen.items()
                          if value != "" and (key in row or key == "opinion_method"))]
    supplied = parameters or {}
    laws = {(case["recommender"], case["steepness"]) for case in cases.values()}
    representative_law = (supplied.get("recommender", "opinion_random"),
                          supplied.get("steepness", 1 if supplied.get("recommender") == "random" else 4))
    if representative_law not in laws:
        if len(laws) != 1:
            raise ValueError("scaling: select a representative recommendation law present in the observations")
        representative_law = next(iter(laws))
    rates = {case["ratio"] for case in cases.values()}
    representative_rate = supplied.get("ratio", 2)
    if representative_rate not in rates:
        if len(rates) != 1:
            raise ValueError("scaling: select a representative relative rate present in the observations")
        representative_rate = next(iter(rates))
    with plt.rc_context(publication_style()):
        fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.9), layout="constrained")
        for row_index, rule in enumerate(RULES):
            for column, channel in ((0, "node"), (2, "edge")):
                ax, error = axes[row_index, column:column + 2]
                for epsilon, color in zip(epsilons, colors):
                    paths = sorted([case for case in cases.values() if case["dynamics"] == rule
                                    and case["epsilon"] == epsilon
                                    and (case["recommender"], case["steepness"]) == representative_law
                                    and case["ratio"] == representative_rate], key=lambda case: case["alpha"])
                    if len({case["alpha"] for case in paths}) != len(paths):
                        raise ValueError("scaling: several trajectories share an alpha; select their source protocol")
                    if paths:
                        reference, largest = paths[0], paths[-1]
                        stop = min(case["tau"][-1] for case in paths)
                        common = reference["tau"][reference["tau"] <= stop]
                        energy = channel + "_energy"
                        values = np.array([np.interp(common, case["tau"], case[energy]) for case in paths])
                        ax.fill_between(common, values.min(0), values.max(0), color=color, alpha=.22, lw=0)
                        ax.plot(reference["tau"], reference[energy], color=color)
                        if len(largest["tau"]) > 1:
                            start = max(float(largest["tau"][1]), min(.1, float(largest["tau"][-1])))
                            targets = np.geomspace(start, largest["tau"][-1], 9)
                            indices = np.unique([np.argmin(np.abs(largest["tau"] - at)) for at in targets])
                            ax.plot(largest["tau"][indices], largest[energy][indices], ls="", marker="o",
                                    mfc="white", color=color, ms=2.8)
                    rows = [item for item in comparisons if item["epsilon"] == epsilon
                            and item["dynamics"] == rule and item["energy"] == channel + "_energy"]
                    updates = sorted({item["alpha"] for item in rows})
                    if updates:
                        error.plot(updates, [100 * max(item["relative_max"] for item in rows if item["alpha"] == alpha)
                                             for alpha in updates], "o-", color=color, ms=2.5)
                ax.set_xscale("symlog", linthresh=1)
                ax.set_xlim(0, max(case["tau"][-1] for case in cases.values()))
                ax.set_xlabel(r"Scaled time $\tau$")
                ax.set_ylabel(r"$\mathcal{U}_\rho/\mathcal{E}_\star$" if channel == "node"
                              else r"$\mathcal{U}_E/\mathcal{E}_\star$")
                ax.set_title(("HK" if rule == "hk" else "Deffuant") + " / " + channel)
                error.set(xscale="log", yscale="log", xlabel=r"Opinion-update rate $\alpha$",
                          ylabel="Maximum gap (%)", title="Maximum error")
                updates = alphas[1:]
                error.set_xticks(updates, [f"{alpha:g}" for alpha in updates])
                error.tick_params(axis="x", labelsize=6.5, rotation=35 if len(updates) > 4 else 0)
        decorate(axes)
        handles: list[Line2D | Patch] = [Line2D([], [], color=color, label=rf"$\epsilon={epsilon:g}$")
                                      for epsilon, color in zip(epsilons, colors)]
        handles += [Line2D([], [], color=".3", label=rf"$\alpha={min(alphas):g}$"),
                    Line2D([], [], color=".3", ls="", marker="o", mfc="white", label=rf"$\alpha={max(alphas):g}$"),
                    Patch(facecolor=".5", alpha=.22, label=f"Range of {len(alphas)} updates")]
        fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    caption = (
        f"Decreasing-update comparison; {cohort_label(chosen)}. Rows: HK and Deffuant; columns: raw node energy, "
        "node error, raw edge energy and edge error. "
        f"Paths use {kernel_label(*representative_law)} at r={representative_rate:g}. "
        f"Solid paths use alpha={min(alphas):g}, hollow markers alpha={max(alphas):g}; "
        f"the envelope spans all {len(alphas)} selected updates on their common observed interval. "
        "It is a calculated range, not a confidence band. Error panels retain the maximum normalized raw-energy "
        "gap over available recommendation laws and relative rates, each against its own smallest-alpha reference. "
        "No time alignment or tail extrapolation is applied. Only physically valid per-update probabilities enter the design."
    )
    return fig, caption, {"parameters": chosen, "alphas": alphas, "confidence_radii": epsilons,
                          "representative": {"recommender": representative_law[0],
                                             "steepness": representative_law[1], "ratio": representative_rate}}


def draw_recommendation(tables, *, parameters=None):
    """Draw response areas and their log ratio with terminal-peak markers."""
    epsilon = (parameters or {}).get("epsilon", .4)
    endpoint = [row for row in tables["mean_release.csv"] if row["epsilon"] == epsilon
                and "effects" in row["roles"].split(",") and truth(row["is_observed_endpoint"])]
    areas, chosen = select_plot_cohort(endpoint, parameters, varying=("ratio",), context="recommendation")
    ratios = [row for row in tables["recommendation.csv"] if row["epsilon"] == epsilon
              and all(field(row, key) == value for key, value in chosen.items() if value != "")]
    keyed = {}
    for row in areas:
        key = tuple(row[name] for name in ("dynamics", "recommender", "steepness", "ratio", "channel"))
        if key in keyed:
            raise ValueError("recommendation: duplicate observations at one selected scientific coordinate")
        keyed[key] = row
    errors = []
    ratio_keys = set()
    for row in ratios:
        key = tuple(row[name] for name in ("dynamics", "recommender", "steepness", "ratio"))
        if key in ratio_keys:
            raise ValueError("recommendation: duplicate ratios at a selected scientific coordinate")
        ratio_keys.add(key)
        node, edge = keyed[(*key, "node")], keyed[(*key, "edge")]
        if min(node["mean_tau"], edge["mean_tau"]) > 0:
            errors.append(abs(np.log(edge["mean_tau"] / node["mean_tau"]) - row["delta"]))
        counts = [item.get("terminal_peak_count", "") for item in (node, edge, row)]
        known = {count for count in counts if count not in (None, "") and np.isfinite(float(count))}
        if len(known) > 1:
            raise ValueError("recommendation: node, edge and ratio peak counts disagree")
    if not errors or max(errors) > 1e-12:
        raise ValueError("log-area-ratio table disagrees with absolute areas")

    def curve(ax, rows, value, flag, color, style, *, positive=False):
        rows = sorted(rows, key=lambda item: item["ratio"])
        if not rows:
            return
        xs = np.array([item["ratio"] if item["ratio"] else .0625 for item in rows])
        ys = np.array([item[value] for item in rows])
        confirmed = np.array([truth(item[flag]) for item in rows])
        visible = np.isfinite(ys) & ((ys > 0) if positive else True)
        connected = confirmed & visible & np.array([item["ratio"] > 0 for item in rows])
        ax.plot(xs, np.where(connected, ys, np.nan), color=color, ls=style)
        markers = np.array([peak_marker(item) for item in rows])
        for marker in ("o", "s", "^", "X"):
            for valid, fill in ((True, color), (False, "white")):
                take = (markers == marker) & (confirmed == valid) & visible
                ax.plot(xs[take], ys[take], marker=marker, ls="", color=color, mfc=fill, ms=3)

    with plt.rc_context(publication_style()):
        fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.5), layout="constrained")
        styles = ("-", ":", "--", "-.", (0, (5, 1, 1, 1)))
        for row_axes, rule in zip(axes, RULES):
            for column, ax in enumerate(row_axes):
                for index, (rec, exponent) in enumerate(KERNELS):
                    rows = [item for item in (areas if column < 2 else ratios)
                            if item["dynamics"] == rule and item["recommender"] == rec
                            and item["steepness"] == exponent
                            and (column == 2 or item["channel"] == ("node", "edge")[column])]
                    curve(ax, rows, "mean_tau" if column < 2 else "delta",
                          "plateau_confirmed" if column < 2 else "confirmed", COLORS[index], styles[index],
                          positive=column < 2)
                rates = sorted({item["ratio"] for item in areas})
                xmax = max(rates) if rates else 32
                ax.set_xscale("log", base=2)
                ax.set_xlim(.05, max(45, xmax * 1.3))
                ticks = sorted({.0625, *[rate for rate in (.25, 1, 4, 16, 32) if rate <= xmax]})
                ax.set_xticks(ticks, ["0" if value == .0625 else f"{value:g}" for value in ticks])
                ax.axvline(.0884, color=".7", ls=":", lw=.5)
                ax.set_title(("HK" if rule == "hk" else "Deffuant") + " / "
                             + ("node area", "edge area", "log area ratio")[column])
                if column < 2:
                    ax.set_yscale("log")
                    ax.set_ylabel((r"$\widehat\Theta_\rho$", r"$\widehat\Theta_E$")[column])
                else:
                    ax.axhline(0, color=".25", ls=(0, (1, 2)), lw=.6)
                    ax.set_ylabel(r"$\log(\widehat\Theta_E/\widehat\Theta_\rho)$")
        for ax in axes[-1]:
            ax.set_xlabel(r"Relative rate $r=q/\alpha$")
        decorate(axes)
        unknown = any(peak_marker(item) == "X" for item in (*areas, *ratios))
        law_handles = [Line2D([], [], color=color, ls=style, label=label)
                       for color, style, label in zip(COLORS, styles, LABELS)]
        peak_handles = peak_legend(unknown=unknown)
        if unknown:
            peak_handles[-1].set_label("Unknown peaks")
        reference_handles = [
            Line2D([], [], color=".3", marker="o", mfc="white", ls="", label="Unconfirmed plateau"),
            Line2D([], [], color=".25", ls=(0, (1, 2)), label="Equal node/edge areas"),
        ]
        # Three semantic groups share two text baselines. Keeping the legends
        # outside layout calculation prevents one group from shifting another.
        for name, handles, columns, left, width in (
            ("recommendation-laws", law_handles, 3, .02, .43),
            ("terminal-peaks", peak_handles, 2, .47, .22),
            ("reference-marks", reference_handles, 1, .72, .27),
        ):
            legend = fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(left, .015, width, .1),
                                bbox_transform=fig.transFigure, ncol=columns, mode="expand", frameon=False,
                                borderaxespad=0, borderpad=.15, columnspacing=.9, handletextpad=.5)
            legend.set_gid(name)
            legend.set_in_layout(False)
        layout = fig.get_layout_engine()
        if isinstance(layout, ConstrainedLayoutEngine):
            layout.set(rect=(0, .12, 1, .88))
    caption = (
        f"Node and edge restricted residual-energy areas and their log ratio at epsilon={epsilon:g}; "
        f"{cohort_label(chosen)}, alpha={chosen.get('alpha')}. Rows: HK and Deffuant. "
        "Marker shape denotes terminal peak count: circle 1, square 2, triangle 3 or more; "
        "X denotes unavailable peak observations. Hollow markers denote unconfirmed terminal plateaus. "
        "Peak counts use the recorded physical-bandwidth terminal-distribution protocol and are not consensus events. "
        "Own endpoint references, observed windows and the isolated q=0 boundary are retained."
    )
    return fig, {"parameters": chosen, "selection": f"epsilon={epsilon:g}; selected scientific cohort",
                 "absolute_area_rows": len(areas), "log_area_ratio_rows": len(ratios),
                 "max_log_area_ratio_check": max(errors), "terminal_peak_unknown_rows": sum(
                     peak_marker(row) == "X" for row in areas),
                 "marker_mapping": {"1": "circle", "2": "square", "3+": "triangle", "unknown": "X"},
                 "legend_layout": {"rows": 2, "groups": ["recommendation-laws", "terminal-peaks", "reference-marks"]},
                 "caption": caption}


def draw_numerical_controls(rows, epsilon, *, parameters=None):
    """Compare grids with a declared reference, stratified by terminal peaks."""
    # A grid comparison holds the other numerical controls at its recorded
    # baseline. This also applies to saved smoke designs with Q=3 rather than
    # importing the formal study's Q=33 into their scientific identity.
    cohort, _ = select_plot_cohort([row for row in rows if row["epsilon"] == epsilon], parameters,
                                  varying=("bins", "quadrature", "dt"), context="numerical controls")
    requested = dict(parameters or {})
    inferred = {}
    for parameter, reference_name in (("quadrature", "reference_quadrature"), ("dt", "reference_dt")):
        if parameter in requested:
            continue
        values = {row[reference_name] for row in cohort if row.get(reference_name) not in (None, "")
                  and np.isfinite(float(row[reference_name]))}
        if len(values) == 1:
            requested[parameter] = inferred[parameter] = next(iter(values))
    selected, chosen = select_plot_cohort(cohort, requested, varying=("bins",), context="numerical controls")
    references = {(row["reference_bins"], row.get("reference_quadrature", ""), row.get("reference_dt", ""))
                  for row in selected}
    if len(references) != 1:
        raise ValueError("numerical controls: several reference grids remain; select an analysis baseline")
    reference, reference_quadrature, reference_dt = next(iter(references))
    spatial = all(value in (None, "") or chosen[parameter] == value
                  for parameter, value in (("quadrature", reference_quadrature), ("dt", reference_dt)))
    grids = sorted({row["bins"] for row in selected} | {reference})
    conditions = sorted({(item["recommender"], item["steepness"], item["channel"]) for item in selected},
                        key=lambda item: (KERNELS.index(item[:2]) if item[:2] in KERNELS else len(KERNELS),
                                          item[:2], ("node", "edge").index(item[2])))
    statuses = list(AGREEMENTS[:2])
    if any(peak_agreement(item) == "unknown" for item in selected):
        statuses.append(AGREEMENTS[2])
    metrics = (("relative_max", "Maximum raw-energy gap (%)"),
               ("mean_relative_change", "Residual-area change (%)"))
    cells = {}
    for item in selected:
        key = (item["dynamics"], item["bins"], item["recommender"], item["steepness"], item["channel"])
        if key in cells:
            raise ValueError("numerical controls: duplicate comparisons at a selected coordinate")
        cells[key] = item
    with plt.rc_context(publication_style()):
        fig, axes = plt.subplots(2 * len(statuses), 2, figsize=(7.1, 1.55 * 2 * len(statuses)),
                                 layout="constrained", squeeze=False)
        for metric_index, (metric, label) in enumerate(metrics):
            finite = [100 * float(item[metric]) for item in selected if np.isfinite(float(item[metric]))]
            norm = Normalize(vmin=0, vmax=max(finite, default=1) or 1)
            metric_axes = []
            heat = None
            for status_index, (status, title) in enumerate(statuses):
                row_index = metric_index * len(statuses) + status_index
                for column, rule in enumerate(RULES):
                    ax = axes[row_index, column]
                    matrix = np.full((len(grids), len(conditions)), np.nan)
                    for i, grid in enumerate(grids):
                        for j, (rec, z, channel) in enumerate(conditions):
                            item = cells.get((rule, grid, rec, z, channel))
                            if item is not None and peak_agreement(item) == status:
                                matrix[i, j] = 100 * item[metric]
                    heat = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap="YlOrRd", norm=norm)
                    for (i, j), value in np.ndenumerate(matrix):
                        if np.isfinite(value):
                            ax.text(j, i, f"{value:.2g}", ha="center", va="center", fontsize=7,
                                    color="white" if norm(value) > .65 else "black")
                    ax.set_xticks(range(len(conditions)),
                                  [f"{kernel_label(rec, z)}\n{channel}" for rec, z, channel in conditions])
                    ax.set_yticks(range(len(grids)), [f"B={grid:g}" + (" (ref)" if grid == reference else "")
                                                     for grid in grids])
                    ax.set_title(("HK" if rule == "hk" else "Deffuant") + " / " + title)
                    ax.set_facecolor(".94")
                    ax.grid(False)
                    metric_axes.append(ax)
            if heat is not None:
                fig.colorbar(heat, ax=metric_axes, label=label, shrink=.85, pad=.02)
        # Heatmap cells are discrete comparisons; do not overlay a Cartesian grid.
        for index, ax in enumerate(axes.flat):
            title = ax.get_title()
            ax.set_title("")
            ax.set_title(f"({chr(97 + index)}) {title}", loc="left", pad=4)
    caption = (
        f"{'Spatial' if spatial else 'Numerical-control'} comparisons against B={reference:g}, "
        f"Q={reference_quadrature}, dt={reference_dt}; {cohort_label({**chosen, 'bins': 'varied'})}. "
        "Same-peak and different-peak comparisons are shown separately, using the declared physical-bandwidth "
        "terminal peak protocol. Unavailable peak counts form a separate panel when present. Gray cells are "
        "absent from that category. Reference self-comparisons are shown only when explicitly supplied "
        "by the analysis table; their zero errors are identified reference rows. "
        "Color scales are shared across categories and update rules for each metric. "
        "Every trajectory retains its observed horizon; no endpoint alignment or tail extrapolation."
    )
    return fig, caption, {"parameters": chosen, "reference_bins": reference, "grids": grids,
                          "reference_controls": {"quadrature": reference_quadrature, "dt": reference_dt},
                          "default_controls": inferred, "comparison_scope": "spatial" if spatial else "numerical_control",
                          "comparisons": len(selected), "peak_groups": [name for name, _ in statuses],
                          "font_style": publication_style()}
