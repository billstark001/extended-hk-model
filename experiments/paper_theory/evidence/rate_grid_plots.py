"""Publication plots for selected rate and grid studies, without batch rules."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import LogLocator, NullFormatter

from common.io.json import fingerprint

from .figure_style import COLORS, LABELS, RULES, publication_style
from .protocol import KERNELS
from .solver_observations import method_name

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
        return method_name(row)
    if name.startswith("moving_") and method_name(row) != "measure_moving":
        return ""
    return row.get(name, "")


def tolerance_coordinates(rows):
    return sorted({(row["epsilon"], row["opinion_tolerance"]) for row in rows})


def tolerance_metadata(rows):
    coordinates = tolerance_coordinates(rows)
    return {
        "opinion_tolerance_relation": "R=epsilon" if all(radius == epsilon for epsilon, radius in coordinates)
        else "fixed R" if len({radius for _, radius in coordinates}) == 1 else "specified by epsilon",
        "opinion_tolerance_coordinates": [
            {"epsilon": epsilon, "opinion_tolerance": radius} for epsilon, radius in coordinates
        ],
    }


def tolerance_caption(rows):
    coordinates = tolerance_coordinates(rows)
    if all(radius == epsilon for epsilon, radius in coordinates):
        return "recommendation tolerance R=epsilon"
    radii = {radius for _, radius in coordinates}
    if len(radii) == 1:
        return f"recommendation tolerance R={next(iter(radii)):g}"
    return "recommendation tolerances " + ", ".join(
        f"R={radius:g} at epsilon={epsilon:g}" for epsilon, radius in coordinates
    )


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
    # A matched support follows the confidence axis. Every row must satisfy
    # the relation, so several widths at one confidence still require a choice.
    matched_tolerance = len({row["epsilon"] for row in rows}) > 1 and all(
        row["opinion_tolerance"] == row["epsilon"] for row in rows
    )
    for key in COHORT_FIELDS:
        if key in varying or key == "opinion_tolerance" and matched_tolerance:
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


def draw_scaling(data, *, parameters=None, comparison_metric="relative_mean_absolute_gap", comparison_horizon=None,
                 window_policy="pair_max_last_value"):
    """Compare the observed alpha range inside one selected solver/grid cohort."""
    from theory.scaling import energy_curve_comparison

    if comparison_metric not in ("relative_mean_absolute_gap", "integrated_absolute_gap"):
        raise ValueError("unknown energy comparison metric: " + str(comparison_metric))
    if window_policy not in ("pair_max_last_value", "common_observed"):
        raise ValueError("unknown energy comparison window policy")
    if window_policy == "pair_max_last_value" and comparison_horizon is not None:
        raise ValueError("pair_max_last_value determines its window from both recorded endpoints")
    display_scale = 100. if comparison_metric == "relative_mean_absolute_gap" else 1.
    units = "percent" if comparison_metric == "relative_mean_absolute_gap" else "energy_times_scaled_time"

    tasks = [task for task in data.plan["tasks"] if task["kind"] == "measure" and "scaling" in task["roles"]
             and (task["id"] in data.bundle.manifest["records"])]
    rows, chosen = select_plot_cohort([
        {**task["parameters"], "id": task["id"], "initial_specification": fingerprint({
            key: value for key, value in task.get("request_options", {}).items() if key.startswith("initial_")
        })} for task in tasks], parameters,
                                      varying=("alpha", "ratio", "request_specification"), context="scaling")
    selected_ids = {row["id"] for row in rows}
    selected = [task for task in tasks if task["id"] in selected_ids]
    cases = {task["id"]: {
        **data.bundle.case(task, fields=False),
        "initial_specification": fingerprint({key: value for key, value in task.get("request_options", {}).items()
                                              if key.startswith("initial_")}),
    } for task in selected}
    alphas = sorted({case["alpha"] for case in cases.values()})
    if len(alphas) < 2:
        raise ValueError("scaling needs at least two selected alpha values")
    epsilons = sorted({case["epsilon"] for case in cases.values()})
    colors = ("#0072b2", "#d55e00", "#009e73", "#cc79a7")
    horizon = float(comparison_horizon) if comparison_horizon is not None else (
        max(float(case["tau"][-1]) for case in cases.values()) if window_policy == "pair_max_last_value"
        else min(float(case["tau"][-1]) for case in cases.values()))
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("comparison horizon must be finite and positive")
    error_points = []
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
    if window_policy == "pair_max_last_value":
        horizon = max(float(case["tau"][-1]) for case in cases.values()
                      if (case["recommender"], case["steepness"]) == representative_law
                      and case["ratio"] == representative_rate)
    with plt.rc_context(publication_style()):
        fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.05), sharex="col", layout="constrained")
        # Compare like quantities without suppressing the y ticks on any panel.
        for group in (axes[:, 0], axes[:, 2], axes[:, 1::2].ravel()):
            for other in group[1:]:
                other.sharey(group[0])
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
                        stop = max(float(case["tau"][-1]) for case in paths) if window_policy == "pair_max_last_value" else min(
                            horizon, min(case["tau"][-1] for case in paths))
                        common = np.unique(np.concatenate([
                            *[case["tau"][case["tau"] < stop] for case in paths], np.array([stop])]))
                        energy = channel + "_energy"
                        values = np.array([np.interp(common, case["tau"], case[energy]) for case in paths])
                        if window_policy == "pair_max_last_value":
                            for index, case in enumerate(paths[1:], start=1):
                                pair_stop = max(float(reference["tau"][-1]), float(case["tau"][-1]))
                                values[index, common > pair_stop] = np.nan
                        ax.fill_between(common, np.nanmin(values, axis=0), np.nanmax(values, axis=0), color=color, alpha=.22, lw=0)
                        reference_stop = min(horizon, float(reference["tau"][-1]))
                        reference_grid = np.unique(np.r_[reference["tau"][reference["tau"] < reference_stop], reference_stop])
                        ax.plot(reference_grid, np.interp(reference_grid, reference["tau"], reference[energy]), color=color)
                        if window_policy == "pair_max_last_value" and reference_stop < stop:
                            ax.plot([reference_stop, stop], [reference[energy][-1]] * 2,
                                    color=color, ls=":", lw=.8)
                        if len(largest["tau"]) > 1:
                            start = max(float(largest["tau"][1]), min(.1, float(largest["tau"][-1])))
                            largest_stop = min(horizon, float(largest["tau"][-1]))
                            targets = np.geomspace(min(start, largest_stop), largest_stop, 9)
                            indices = np.unique([np.argmin(np.abs(largest["tau"] - at)) for at in targets])
                            indices = indices[largest["tau"][indices] <= horizon]
                            ax.plot(largest["tau"][indices], largest[energy][indices], ls="", marker="o",
                                    mfc="white", color=color, ms=2.8)
                            largest_pair_stop = max(float(reference["tau"][-1]), float(largest["tau"][-1]))
                            if window_policy == "pair_max_last_value" and largest_stop < largest_pair_stop:
                                ax.plot([largest_stop, largest_pair_stop], [largest[energy][-1]] * 2,
                                        color=color, ls=":", lw=.8)
                        updates, changes = [], []
                        for case in paths[1:]:
                            comparison = energy_curve_comparison(reference["tau"], reference[energy],
                                case["tau"], case[energy], horizon=None if window_policy == "pair_max_last_value"
                                else horizon, window_policy=window_policy)
                            value = float(comparison[comparison_metric])
                            updates.append(case["alpha"])
                            changes.append(display_scale * value)
                            error_points.append({"epsilon": epsilon, "dynamics": rule, "channel": channel,
                                "recommender": representative_law[0], "steepness": representative_law[1],
                                "ratio": representative_rate, "alpha": case["alpha"],
                                "reference_alpha": reference["alpha"],
                                "metric_value": float(value) if np.isfinite(value) else None,
                                "display_value": float(display_scale * value) if np.isfinite(value) else None,
                                **{key: (None if isinstance(item, (float, np.floating)) and not np.isfinite(item) else item)
                                   for key, item in comparison.items() if key != comparison_metric}})
                        error.plot(updates, changes, "o-", color=color, ms=2.5)
                ax.set_xscale("symlog", linthresh=1)
                ax.set_xlim(0, horizon)
                if row_index:
                    ax.set_xlabel(r"Scaled time $\tau$")
                    error.set_xlabel(r"Opinion-update rate $\alpha$")
                ax.set_ylabel(r"$\mathcal{U}_\rho/\mathcal{E}_\star$" if channel == "node"
                              else r"$\mathcal{U}_E/\mathcal{E}_\star$")
                ax.set_title(("HK" if rule == "hk" else "Deffuant") + " / " + channel)
                error.set(xscale="log",
                          ylabel="Mean energy gap (%)" if display_scale == 100. else "Integrated energy gap",
                          title=f"{channel.capitalize()} energy gap")
                panel = [point for point in error_points if point["dynamics"] == rule and point["channel"] == channel]
                if not any(point["display_value"] is not None for point in panel):
                    error.text(.5, .5, "Insufficient time coverage", transform=error.transAxes,
                               ha="center", va="center", color=".4", fontsize=7)
                if any(point["coverage_status"] != "complete" for point in panel):
                    counts = [f"epsilon={epsilon:g}: " + str(sum(point["coverage_status"] == "complete"
                              for point in panel if point["epsilon"] == epsilon)) + "/" +
                              str(sum(point["epsilon"] == epsilon for point in panel)) for epsilon in epsilons]
                    error.text(.02, .98, "Coverage\n" + "\n".join(counts), transform=error.transAxes,
                               va="top", fontsize=6, color=".35")
                updates = alphas[1:]
                error.set_xticks(updates, [f"{alpha:g}" for alpha in updates])
                error.tick_params(axis="x", labelsize=6.5, rotation=35 if len(updates) > 5 else 0)
        for ax in axes[0]:
            ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        gaps = [p["display_value"] for p in error_points if p["display_value"] is not None]
        gap_axis = axes[0, 1]
        if gaps and min(gaps) == 0:
            positive = [value for value in gaps if value > 0]
            gap_axis.set_yscale("symlog", linthresh=min(positive) / 10 if positive else 1.)
            gap_axis.set_ylim(bottom=0)
        elif gaps:
            gap_axis.set_yscale("log")
            gap_axis.yaxis.set_major_locator(LogLocator(numticks=8))
        decorate(axes)
        handles: list[Line2D | Patch] = [Line2D([], [], color=color, label=rf"$\epsilon={epsilon:g}$")
                                      for epsilon, color in zip(epsilons, colors)]
        handles += [Line2D([], [], color=".3", label=rf"$\alpha={min(alphas):g}$"),
                    Line2D([], [], color=".3", ls="", marker="o", mfc="white", label=rf"$\alpha={max(alphas):g}$"),
                    Patch(facecolor=".5", alpha=.22, label=f"Range of {len(alphas)} updates")]
        if window_policy == "pair_max_last_value":
            handles.append(Line2D([], [], color=".3", ls=":", label="Last-value continuation"))
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False,
                   columnspacing=1.2, handlelength=1.6, handletextpad=.5)
    caption = (
        f"Decreasing-update comparison; {cohort_label(chosen)}; {tolerance_caption(rows)}. "
        "Rows: HK and Deffuant; columns: raw node energy, "
        "node error, raw edge energy and edge error. "
        f"Paths use {kernel_label(*representative_law)} at r={representative_rate:g}. "
        f"Solid paths use alpha={min(alphas):g}, hollow markers alpha={max(alphas):g}; "
        f"the envelope spans the {len(alphas)} selected updates on their defined comparison intervals. "
        "It is a calculated range, not a confidence band. The energy and difference panels use the same "
        "recommendation law and relative rate, each against its own smallest-alpha reference. "
        + ("Differences are the time-averaged absolute raw-energy gap divided by reference initial energy; "
           "only the plotted fraction is multiplied by100 to display percent. " if display_scale == 100. else
           "Differences are the raw integral of the absolute energy gap, without percent conversion or normalization. ")
        + ("Each pair uses T=max(T_reference,T_candidate), with the shorter curve continued at its last recorded "
           "value; the normalization uses that pair's T. Dotted energy tails and the envelope include this explicitly "
           "chosen constant continuation, not additional observations. Each candidate enters the envelope only "
           "through its pair's T; the reference remains available through the longest compared window. "
           if window_policy == "pair_max_last_value" else
           f"All comparisons use one explicit interval [0,{horizon:g}]; missing time coverage remains unavailable, "
           "without extending either stopped trajectory. ")
        + "The absolute difference of piecewise-linear trajectories is integrated with zero crossings included. "
        "No individual plateau is subtracted. Zero changes remain visible. No time alignment is applied. "
        "Only physically valid per-update probabilities enter the design."
    )
    return fig, caption, {"parameters": chosen, "alphas": alphas, "confidence_radii": epsilons,
                          "comparison_rows": len(error_points),
                          "metric": comparison_metric, "metric_units": units, "display_scale": display_scale,
                          "comparison_horizon_tau": horizon if window_policy == "common_observed" else None,
                          "window_policy": window_policy, "aggregation": "displayed_configuration",
                          "comparison_horizons_tau": sorted({point["comparison_horizon_tau"] for point in error_points}),
                          "comparison_horizon_range_tau": [min(point["comparison_horizon_tau"] for point in error_points),
                                                            max(point["comparison_horizon_tau"] for point in error_points)]
                          if error_points else [],
                          "coverage": {status: sum(point["coverage_status"] == status for point in error_points)
                                       for status in ("complete", "insufficient_time_coverage")},
                          "error_points": error_points,
                          **tolerance_metadata(rows),
                          "representative": {"recommender": representative_law[0],
                                             "steepness": representative_law[1], "ratio": representative_rate}}


def draw_recommendation(tables, *, parameters=None):
    """Draw response areas and their log ratio with terminal-peak markers."""
    epsilon = (parameters or {}).get("epsilon", .4)
    endpoint = [row for row in tables["mean_release"] if row["epsilon"] == epsilon
                and "effects" in row["roles"].split(",") and truth(row["is_observed_endpoint"])]
    areas, chosen = select_plot_cohort(endpoint, parameters, varying=("ratio",), context="recommendation")
    ratios = [row for row in tables["recommendation"] if row["epsilon"] == epsilon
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
                             + ("Node relaxation time", "Edge relaxation time", "Log time ratio")[column])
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
            Line2D([], [], color=".25", ls=(0, (1, 2)), label="Equal node/edge times"),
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
        f"Node and edge finite-window integrated energy-relaxation times and their log ratio at epsilon={epsilon:g}; "
        f"{cohort_label(chosen)}, alpha={chosen.get('alpha')}; {tolerance_caption(areas)}. Rows: HK and Deffuant. "
        "Marker shape denotes terminal peak count: circle 1, square 2, triangle 3 or more; "
        "X denotes unavailable peak observations. Hollow markers denote unconfirmed terminal plateaus. "
        "Peak counts use the recorded physical-bandwidth terminal-distribution protocol and are not consensus events. "
        "Own endpoint references, observed windows and the isolated q=0 boundary are retained."
    )
    return fig, {"parameters": chosen, "selection": f"epsilon={epsilon:g}; selected scientific cohort",
                 **tolerance_metadata(areas),
                 "absolute_area_rows": len(areas), "log_area_ratio_rows": len(ratios),
                 "max_log_area_ratio_check": max(errors), "terminal_peak_unknown_rows": sum(
                     peak_marker(row) == "X" for row in areas),
                 "marker_mapping": {"1": "circle", "2": "square", "3+": "triangle", "unknown": "X"},
                 "legend_layout": {"rows": 2, "groups": ["recommendation-laws", "terminal-peaks", "reference-marks"]},
                 "caption": caption}


def draw_numerical_controls(rows, epsilon=None, *, parameters=None,
                            comparison_metric="relative_mean_absolute_gap", comparison_horizon=None,
                            window_policy="pair_max_last_value"):
    """Show precomputed full-energy gaps on one declared comparison window."""
    if comparison_metric not in ("relative_mean_absolute_gap", "integrated_absolute_gap"):
        raise ValueError("numerical controls: unsupported energy comparison metric")
    if window_policy not in ("pair_max_last_value", "common_observed"):
        raise ValueError("numerical controls: unsupported comparison window policy")
    pairwise = window_policy == "pair_max_last_value"
    if pairwise and comparison_horizon is not None:
        raise ValueError("numerical controls: pairwise endpoint windows do not accept a fixed comparison horizon")
    normalized = comparison_metric == "relative_mean_absolute_gap"
    display_scale = 100. if normalized else 1.
    units = "percent" if normalized else "energy_times_scaled_time"
    metric_label = "Mean energy gap (%)" if normalized else "Integrated energy gap"
    requested = dict(parameters or {})
    if epsilon is not None:
        if "epsilon" in requested and requested["epsilon"] != epsilon:
            raise ValueError("numerical controls: conflicting confidence-radius selections")
        requested["epsilon"] = epsilon
    # Spatial, quadrature and physical-step controls belong in the same audit.
    # Their requested stopping/recording steps may differ with dt; the analysis
    # retains each actual window and validates its own initialization contract.
    cohort, chosen = select_plot_cohort(rows, requested,
                                       varying=("bins", "quadrature", "dt", "request_specification"),
                                       context="numerical controls")
    if any(item.get("window_policy") != window_policy for item in cohort):
        raise ValueError("numerical controls: comparison row window policy differs from the requested policy")
    if comparison_horizon is not None:
        if not np.isfinite(comparison_horizon) or comparison_horizon <= 0:
            raise ValueError("numerical controls: comparison horizon must be finite and positive")
        if any("comparison_horizon_tau" not in item for item in cohort):
            raise ValueError("numerical controls: missing full-energy comparison window; recompute numerical comparisons")
        cohort = [item for item in cohort if item["comparison_horizon_tau"] == comparison_horizon]
        if not cohort:
            raise ValueError("numerical controls: no comparisons use the requested comparison window")
    references = {(row["reference_bins"], row.get("reference_quadrature", ""), row.get("reference_dt", ""))
                  for row in cohort}
    if len(references) != 1:
        raise ValueError("numerical controls: several reference controls remain; select an analysis baseline")
    reference = next(iter(references))
    if any(value in (None, "") or not np.isfinite(float(value)) for value in reference):
        raise ValueError("numerical controls: a declared B/Q/dt reference is required")

    def control(item):
        return item["bins"], item["quadrature"], item["dt"]

    selected = [row for row in cohort if control(row) != reference]
    if not selected:
        raise ValueError("numerical controls: no non-reference controls remain")
    if not pairwise and comparison_horizon is None:
        if any("comparison_horizon_tau" not in item for item in selected):
            raise ValueError("numerical controls: missing full-energy comparison window; recompute numerical comparisons")
        inferred_horizons = {item["comparison_horizon_tau"] for item in selected}
        if len(inferred_horizons) != 1:
            raise ValueError("numerical controls: several comparison windows remain; select comparison_horizon explicitly")
        comparison_horizon = next(iter(inferred_horizons))
    if not pairwise and (not np.isfinite(comparison_horizon) or comparison_horizon <= 0):
        raise ValueError("numerical controls: comparison horizon must be finite and positive")

    def control_order(values):
        bins, quadrature, dt = values
        if quadrature == reference[1] and dt == reference[2]:
            return 0, bins, quadrature, dt
        if bins == reference[0] and dt == reference[2]:
            return 1, quadrature, bins, dt
        if bins == reference[0] and quadrature == reference[1]:
            return 2, dt, bins, quadrature
        return 3, bins, quadrature, dt

    def control_label(values):
        bins, quadrature, dt = values
        if quadrature == reference[1] and dt == reference[2]:
            return f"B{bins:g}"
        if bins == reference[0] and dt == reference[2]:
            return f"Q{quadrature:g}"
        if bins == reference[0] and quadrature == reference[1]:
            return f"dt{dt:g}"
        return f"B{bins:g}/Q{quadrature:g}/dt{dt:g}"

    controls = sorted({control(row) for row in selected}, key=control_order)
    epsilons = sorted({row["epsilon"] for row in selected})
    preferred_laws = (("structure_random_l0", 4), ("opinion_random", 4))
    laws = sorted({(row["recommender"], row["steepness"]) for row in selected},
                  key=lambda law: (preferred_laws.index(law) if law in preferred_laws else len(preferred_laws), law))
    columns = [(rule, channel) for rule in RULES for channel in ("node", "edge")
               if any(row["dynamics"] == rule and row["channel"] == channel for row in selected)]
    cells = {}
    unknown_cells = []
    coverage_rows = []
    coverage = {"complete": 0, "insufficient_time_coverage": 0}
    observed_coverage = {"complete": 0, "last_value_extended": 0, "insufficient_time_coverage": 0}
    horizons = []
    undefined_metric_cells = []
    for item in selected:
        key = ((item["recommender"], item["steepness"]), item["epsilon"], control(item),
               item["dynamics"], item["channel"])
        if key in cells:
            raise ValueError("numerical controls: duplicate comparisons at a selected coordinate")
        required = (comparison_metric, "coverage_status", "comparison_horizon_tau", "observed_coverage_status",
                    "observed_horizon_tau", "reference_observed_horizon_tau", "held_duration_tau", "reference_held_duration_tau")
        if any(name not in item for name in required):
            raise ValueError("numerical controls: missing full-energy comparison fields; recompute numerical comparisons")
        horizon = float(item["comparison_horizon_tau"])
        if not np.isfinite(horizon) or horizon <= 0:
            raise ValueError("numerical controls: comparison row horizon must be finite and positive")
        if not pairwise and horizon != comparison_horizon:
            raise ValueError("numerical controls: comparison row horizon differs from the requested window")
        if pairwise:
            observed = float(item["observed_horizon_tau"])
            reference_observed = float(item["reference_observed_horizon_tau"])
            if (not np.isfinite([observed, reference_observed]).all() or min(observed, reference_observed) <= 0
                    or horizon != max(observed, reference_observed)):
                raise ValueError("numerical controls: pairwise comparison window must end at the later recorded endpoint")
            held, reference_held = horizon - observed, horizon - reference_observed
            if item["held_duration_tau"] != held or item["reference_held_duration_tau"] != reference_held:
                raise ValueError("numerical controls: held durations differ from the recorded endpoints")
            expected_observed = "last_value_extended" if max(held, reference_held) > 0 else "complete"
            if item["coverage_status"] != "complete" or item["observed_coverage_status"] != expected_observed:
                raise ValueError("numerical controls: pairwise coverage metadata differs from the last-value extension")
        elif (item["held_duration_tau"] != 0 or item["reference_held_duration_tau"] != 0
              or item["observed_coverage_status"] != item["coverage_status"]):
            raise ValueError("numerical controls: fixed observed windows cannot contain a last-value extension")
        status = item["coverage_status"]
        if status not in coverage:
            raise ValueError("numerical controls: unsupported comparison coverage status")
        if item["observed_coverage_status"] not in observed_coverage:
            raise ValueError("numerical controls: unsupported observed coverage status")
        value = float(item[comparison_metric])
        if np.isfinite(value) and value < 0:
            raise ValueError("numerical controls require nonnegative energy gaps")
        coverage[status] += 1
        observed_coverage[item["observed_coverage_status"]] += 1
        horizons.append(horizon)
        cells[key] = item
        record = {name: item.get(name, "") for name in (
            "id", "recommender", "steepness", "epsilon", "bins", "quadrature", "dt", "dynamics", "channel",
            "normalization_status", "observed_horizon_tau", "reference_observed_horizon_tau",
            "observed_coverage_status", "held_duration_tau", "reference_held_duration_tau")}
        record.update(peak_agreement=peak_agreement(item), coverage_status=status,
                      comparison_horizon_tau=horizon, window_policy=window_policy,
                      metric_value=value if np.isfinite(value) else None,
                      display_value=display_scale * value if status == "complete" and np.isfinite(value) else None)
        coverage_rows.append(record)
        if peak_agreement(item) == "unknown":
            unknown_cells.append(record)
        if status == "complete" and not np.isfinite(value):
            undefined_metric_cells.append(record)
    finite = [display_scale * float(item[comparison_metric]) for item in selected
              if item["coverage_status"] == "complete" and peak_agreement(item) == "same_peaks"
              and np.isfinite(float(item[comparison_metric]))]
    positive = [value for value in finite if value > 0]
    logarithmic = bool(positive and max(positive) / min(positive) >= 100)
    norm = (LogNorm(vmin=min(positive), vmax=max(positive)) if logarithmic
            else Normalize(vmin=0, vmax=max(finite, default=1) or 1))
    panel_labels = []
    different_color = "#7b3294"
    unique_horizons = sorted(set(horizons))
    window_title = "pairwise endpoint windows" if pairwise else rf"$T={comparison_horizon:g}$"
    with plt.rc_context(publication_style()):
        fig, axes = plt.subplots(len(laws), len(epsilons),
                                 figsize=(2.36 * len(epsilons), 1.41 * len(laws) + .25),
                                 layout="constrained", squeeze=False)
        layout = fig.get_layout_engine()
        if isinstance(layout, ConstrainedLayoutEngine):
            layout.set(h_pad=.02, w_pad=.025, hspace=.035, wspace=.025)
        fig.suptitle(metric_label + "; " + window_title, fontsize=8)
        image = None
        cmap = plt.get_cmap("YlOrRd")
        for law_index, law in enumerate(laws):
            for epsilon_index, radius in enumerate(epsilons):
                letter = chr(97 + law_index * len(epsilons) + epsilon_index)
                panel_labels.append({"law": kernel_label(*law), "epsilon": radius, "panel": letter})
                ax = axes[law_index, epsilon_index]
                matrix = np.full((len(controls), len(columns)), np.nan)
                different, unknown, unavailable = [], [], []
                for i, values in enumerate(controls):
                    for j, (rule, channel) in enumerate(columns):
                        item = cells.get((law, radius, values, rule, channel))
                        if item is None:
                            continue
                        agreement = peak_agreement(item)
                        if item["coverage_status"] == "insufficient_time_coverage":
                            unavailable.append((i, j, "—?" if agreement == "unknown" else "—", True))
                            continue
                        value = display_scale * float(item[comparison_metric])
                        if not np.isfinite(value):
                            unavailable.append((i, j, "n/a?" if agreement == "unknown" else "n/a", False))
                            continue
                        if agreement == "unknown":
                            unknown.append((i, j))
                        elif agreement == "different_peaks":
                            different.append((i, j, value))
                        else:
                            matrix[i, j] = value
                image = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap=cmap, norm=norm)
                for (i, j), value in np.ndenumerate(matrix):
                    if not np.isfinite(value):
                        continue
                    if value == 0 and logarithmic:
                        # A true zero remains distinct from absent observations.
                        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=cmap(0.), edgecolor="none",
                                               gid="same-peaks-zero"))
                    color = "white" if value > 0 and float(norm(value)) > .65 else "black"
                    number = f"{value:.0f}" if 100 <= value < 10000 else f"{value:.2g}"
                    ax.text(j, i, number, ha="center", va="center", fontsize=7, color=color)
                for i, j, value in different:
                    ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=different_color, edgecolor="none",
                                           gid="different-peaks"))
                    number = (f"{value:.0f}" if 100 <= value < 10000 else f"{value:.2g}") if np.isfinite(value) else "n/a"
                    ax.text(j, i, number, ha="center", va="center", fontsize=7, color="white")
                for i, j in unknown:
                    ax.text(j, i, "?", ha="center", va="center", fontsize=7, color=".35")
                for i, j, marker, insufficient in unavailable:
                    if insufficient:
                        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=".94", edgecolor=".75",
                                               hatch="///", linewidth=0, gid="insufficient-time-coverage"))
                    ax.text(j, i, marker, ha="center", va="center", fontsize=7, color=".25")
                ax.set_yticks(range(len(controls)), [control_label(values) for values in controls])
                ax.set_xticks(range(len(columns)),
                              [("HK" if rule == "hk" else "D") + (" n" if channel == "node" else " e")
                               for rule, channel in columns], rotation=32, ha="right")
                ax.tick_params(axis="x", bottom=law_index == len(laws) - 1,
                               labelbottom=law_index == len(laws) - 1, pad=1)
                ax.tick_params(axis="y", length=2.5, pad=2)
                ax.set_title(f"({letter}) {kernel_label(*law)}, " + rf"$\epsilon={radius:g}$", loc="left", pad=3)
                ax.set_facecolor(".94")
                ax.grid(False)
        if image is not None and finite:
            colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), label=metric_label + ", same peaks",
                                   fraction=.025, pad=.015, aspect=38, shrink=.94)
            colorbar.ax.tick_params(labelsize=7)
        handles: list[Line2D | Patch] = [Patch(facecolor=different_color, label="Different peak counts")]
        if unknown_cells:
            handles.append(Line2D([], [], color=".35", marker="$?$", ls="", label="Peak count unavailable"))
        if coverage["insufficient_time_coverage"]:
            handles.append(Patch(facecolor=".94", edgecolor=".75", hatch="///", label="Incomplete comparison window (—)"))
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
    reference_bins, reference_quadrature, reference_dt = reference
    quadrature_scope = " (HK only)" if chosen["opinion_method"] == "measure_moving" else ""
    caption = (
        "Full-energy L1 differences from the declared reference "
        f"B={reference_bins:g}, Q={reference_quadrature:g}, dt={reference_dt:g}. "
        + ("Each pair uses [0,T] with T equal to the later recorded endpoint. The shorter energy curve is held at "
           "its last recorded value up to T. This last-value extension is a user-specified approximation, not an "
           "observed continuation. Comparison-window coverage is complete after that extension; observed coverage "
           "and each held duration remain explicit in the metadata. "
           if pairwise else f"The comparison window is [0,T] with T={comparison_horizon:g}; no tail is extrapolated. ")
        + ("Numbers are 100 times integral_0^T |U-U_ref| d(tau) divided by T U_ref(0). "
           if normalized else "Numbers are integral_0^T |U-U_ref| d(tau), without normalization or a factor of 100. ")
        + "No terminal plateau is subtracted from either energy curve. "
        f"Each confidence panel uses {tolerance_caption(cohort)}. "
        "The reference does not occupy a control row. Structure4 is above Opinion4 when both are present; "
        "columns are the selected confidence radii. Each lettered panel combines the peak-count categories "
        "without maximizing across recommendation laws. Same-peak cells use the energy-gap gradient; "
        "different-peak cells use one fixed purple category color, independent of energy-gap magnitude. "
        "HK denotes Hegselmann-Krause, D Deffuant, n node (opinion) energy, and e edge energy. "
        f"Each row varies the bin count B, the Gauss-Hermite point count Q{quadrature_scope}, or the physical step dt. "
        "Hatched gray cells with — in the fixed observed-window policy have insufficient "
        "recorded time coverage; no smaller window or extrapolated tail replaces T. n/a marks an undefined metric "
        "despite complete comparison-window coverage. "
        "? explicitly marks unavailable peak counts and is appended to the missing-value marker when both are unavailable. "
        "Peak categories use each trajectory's recorded endpoint, not its state at T; their identities remain in metadata "
        "even when the energy comparison has insufficient coverage. Plain gray cells have no plotted value or are absent. "
        + ("The colorbar uses only positive complete same-peak energy gaps on a logarithmic scale; true same-peak zeros are labeled 0 in the lightest color. "
           if logarithmic else "The colorbar uses only complete same-peak energy gaps on a linear scale, including zero. "
           if finite else "No finite complete same-peak energy gaps are available, so no numerical colorbar is shown. ")
    )
    assert norm.vmin is not None and norm.vmax is not None
    return fig, caption, {
        "parameters": chosen, "metric": comparison_metric, "metric_units": units,
        "display_scale": display_scale, "comparison_horizon_tau": None if pairwise else comparison_horizon,
        "window_policy": window_policy, "comparison_horizons_tau": unique_horizons,
        "comparison_horizon_range_tau": [min(unique_horizons), max(unique_horizons)],
        "coverage": coverage, "observed_coverage": observed_coverage,
        "coverage_rows": coverage_rows, "undefined_metric_cells": undefined_metric_cells,
        "peak_count_time_basis": "each_recorded_endpoint_not_comparison_horizon",
        **tolerance_metadata(cohort),
        "reference_bins": reference_bins, "reference_controls": {"quadrature": reference_quadrature, "dt": reference_dt},
        "reference_rows_omitted": len(cohort) - len(selected),
        "controls": [{"bins": values[0], "quadrature": values[1], "dt": values[2], "label": control_label(values)}
                     for values in controls],
        "control_labels": [control_label(values) for values in controls],
        "grids": sorted({values[0] for values in controls}), "confidence_radii": epsilons,
        "law_order": [kernel_label(*law) for law in laws], "panel_labels": panel_labels,
        "panel_layout": "combined_peak_categories", "different_peak_color": different_color,
        "different_peak_color_scale": "categorical", "color_scale_scope": "same_peaks",
        "same_peak_finite_comparisons": len(finite),
        "different_peak_comparisons": sum(peak_agreement(item) == "different_peaks" for item in selected),
        "comparisons": len(selected), "peak_groups": ["same_peaks", "different_peaks"] + (["unknown"] if unknown_cells else []),
        "unknown_cells": unknown_cells, "unknown_display": "? in the combined panel, never classified",
        "color_scale": "log_positive" if logarithmic else "linear" if finite else "no_same_peak_values",
        "color_min": float(norm.vmin) if finite else None, "color_max": float(norm.vmax) if finite else None,
        "zero_policy": "same-peak zeros are labeled 0 in the lightest color; different peaks retain their category color",
        "font_style": publication_style(),
    }
