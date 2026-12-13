"""Publication plots for selected rate and grid studies, without batch rules."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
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
    tolerances = set(tolerance_coordinates(rows))
    # Cohort horizons describe the requested experiment. The actual common
    # interval is retained separately as comparison_horizon_tau by analysis,
    # so early-stopped trajectories remain in this same scientific cohort.
    comparisons = [row for row in data.rows("scaling", None)
                   if (row["epsilon"], row["opinion_tolerance"]) in tolerances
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
        f"Decreasing-update comparison; {cohort_label(chosen)}; {tolerance_caption(rows)}. "
        "Rows: HK and Deffuant; columns: raw node energy, "
        "node error, raw edge energy and edge error. "
        f"Paths use {kernel_label(*representative_law)} at r={representative_rate:g}. "
        f"Solid paths use alpha={min(alphas):g}, hollow markers alpha={max(alphas):g}; "
        f"the envelope spans all {len(alphas)} selected updates on their common observed interval. "
        "It is a calculated range, not a confidence band. Error panels retain the maximum normalized raw-energy "
        "gap over available recommendation laws and relative rates, each against its own smallest-alpha reference. "
        "No time alignment or tail extrapolation is applied. Only physically valid per-update probabilities enter the design."
    )
    return fig, caption, {"parameters": chosen, "alphas": alphas, "confidence_radii": epsilons,
                          "comparison_rows": len(comparisons),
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


def draw_numerical_controls(rows, epsilon=None, *, parameters=None):
    """Show area changes by law and confidence, split by terminal peak count."""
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
    for item in selected:
        key = ((item["recommender"], item["steepness"]), item["epsilon"], control(item),
               item["dynamics"], item["channel"])
        if key in cells:
            raise ValueError("numerical controls: duplicate comparisons at a selected coordinate")
        cells[key] = item
        if peak_agreement(item) == "unknown":
            value = float(item["mean_relative_change"])
            unknown_cells.append({"recommender": item["recommender"], "steepness": item["steepness"],
                                  "epsilon": item["epsilon"], "bins": item["bins"],
                                  "quadrature": item["quadrature"], "dt": item["dt"],
                                  "dynamics": item["dynamics"], "channel": item["channel"],
                                  "area_change_percent": 100 * value if np.isfinite(value) else None,
                                  "id": item.get("id", "")})
    finite = [100 * float(item["mean_relative_change"]) for item in selected
              if np.isfinite(float(item["mean_relative_change"]))]
    if any(value < 0 for value in finite):
        raise ValueError("numerical controls require nonnegative relative-area changes")
    positive = [value for value in finite if value > 0]
    logarithmic = bool(positive and max(positive) / min(positive) >= 100)
    norm = (LogNorm(vmin=min(positive), vmax=max(positive)) if logarithmic
            else Normalize(vmin=0, vmax=max(finite, default=1) or 1))
    panel_labels = []
    with plt.rc_context(publication_style()):
        fig, axes = plt.subplots(2 * len(laws), len(epsilons),
                                 figsize=(2.36 * len(epsilons), 2.45 * len(laws) + .2),
                                 layout="constrained", squeeze=False)
        layout = fig.get_layout_engine()
        if isinstance(layout, ConstrainedLayoutEngine):
            layout.set(h_pad=.02, w_pad=.025, hspace=.035, wspace=.025)
        image = None
        cmap = plt.get_cmap("YlOrRd")
        for law_index, law in enumerate(laws):
            for epsilon_index, radius in enumerate(epsilons):
                letter = chr(97 + law_index * len(epsilons) + epsilon_index)
                panel_labels.append({"law": kernel_label(*law), "epsilon": radius,
                                     "same_peaks": letter + "1", "different_peaks": letter + "2"})
                for category_index, category in enumerate(("same_peaks", "different_peaks")):
                    ax = axes[2 * law_index + category_index, epsilon_index]
                    matrix = np.full((len(controls), len(columns)), np.nan)
                    unknown = []
                    for i, values in enumerate(controls):
                        for j, (rule, channel) in enumerate(columns):
                            item = cells.get((law, radius, values, rule, channel))
                            if item is None:
                                continue
                            agreement = peak_agreement(item)
                            if agreement == "unknown":
                                unknown.append((i, j))
                            elif agreement == category:
                                matrix[i, j] = 100 * item["mean_relative_change"]
                    image = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap=cmap, norm=norm)
                    for (i, j), value in np.ndenumerate(matrix):
                        if not np.isfinite(value):
                            continue
                        if value == 0 and logarithmic:
                            # LogNorm has no zero: show a true recorded zero in
                            # the lightest color, distinctly from absent cells.
                            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=cmap(0.), edgecolor="none"))
                        color = "white" if value > 0 and float(norm(value)) > .65 else "black"
                        number = f"{value:.0f}" if 100 <= value < 10000 else f"{value:.2g}"
                        ax.text(j, i, number, ha="center", va="center", fontsize=7, color=color)
                    for i, j in unknown:
                        ax.text(j, i, "?", ha="center", va="center", fontsize=7, color=".35")
                    ax.set_yticks(range(len(controls)), [control_label(values) for values in controls])
                    ax.set_xticks(range(len(columns)),
                                  [("HK" if rule == "hk" else "D") + (" n" if channel == "node" else " e")
                                   for rule, channel in columns],
                                  rotation=32, ha="right")
                    ax.tick_params(axis="x", bottom=bool(category_index), labelbottom=bool(category_index), pad=1)
                    ax.tick_params(axis="y", length=2.5, pad=2)
                    title = (f"({letter}1) {kernel_label(*law)}, " + rf"$\epsilon={radius:g}$" + ": same"
                             if category_index == 0 else f"({letter}2) different peaks")
                    ax.set_title(title, loc="left", pad=3)
                    ax.set_facecolor(".94")
                    ax.grid(False)
        if image is not None:
            colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), label="Area change (%)",
                                   fraction=.025, pad=.015, aspect=38, shrink=.94)
            colorbar.ax.tick_params(labelsize=7)
    reference_bins, reference_quadrature, reference_dt = reference
    caption = (
        "Restricted residual-area changes relative to the declared reference "
        f"B={reference_bins:g}, Q={reference_quadrature:g}, dt={reference_dt:g}. "
        f"Each confidence panel uses {tolerance_caption(cohort)}. "
        "The reference does not occupy a control row. Structure4 is above Opinion4 when both are present; "
        "columns are the selected confidence radii. Each lettered block separates equal terminal peak counts "
        "(subpanel 1) from different counts (subpanel 2), without maximizing across recommendation laws. "
        "HK denotes Hegselmann-Krause, D Deffuant, n node (opinion) energy, and e edge energy. "
        "B labels vary bins, Q labels quadrature, and dt labels the physical step, holding the other controls "
        "at the reference values. Numbers are 100 times the absolute relative change in restricted area. "
        "Gray cells are outside that category or absent; ? explicitly marks unavailable peak counts, whose "
        "area changes remain in the accompanying metadata and are not assigned to either category. "
        + ("One logarithmic color scale covers all positive area changes; true zeros are labeled 0 in the lightest color. "
           if logarithmic else "One linear color scale, including zero, is shared by every panel. ")
        + "Trajectories retain their own observed endpoints and reference-window protocol; no tail is extrapolated."
    )
    assert norm.vmin is not None and norm.vmax is not None
    return fig, caption, {
        "parameters": chosen, "metric": "mean_relative_change", "metric_units": "percent",
        **tolerance_metadata(cohort),
        "reference_bins": reference_bins, "reference_controls": {"quadrature": reference_quadrature, "dt": reference_dt},
        "reference_rows_omitted": len(cohort) - len(selected),
        "controls": [{"bins": values[0], "quadrature": values[1], "dt": values[2], "label": control_label(values)}
                     for values in controls],
        "control_labels": [control_label(values) for values in controls],
        "grids": sorted({values[0] for values in controls}), "confidence_radii": epsilons,
        "law_order": [kernel_label(*law) for law in laws], "panel_labels": panel_labels,
        "comparisons": len(selected), "peak_groups": ["same_peaks", "different_peaks"] + (["unknown"] if unknown_cells else []),
        "unknown_cells": unknown_cells, "unknown_display": "? in both categories, never classified",
        "color_scale": "log_positive" if logarithmic else "linear", "color_min": float(norm.vmin),
        "color_max": float(norm.vmax), "zero_policy": "recorded zeros are labeled 0 in the lightest color",
        "font_style": publication_style(),
    }
