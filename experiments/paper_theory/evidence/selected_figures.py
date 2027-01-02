"""Manuscript-design layouts from authenticated tables, including fresh repetitions.

These renderers contain no observed data and never execute a model.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullFormatter

from common.io.tables import write_dict_rows

COLORS = ("#555555", "#86b5d8", "#166da8", "#eba981", "#bd4e19")
LABELS = ("Random", "Opinion1", "Opinion4", "Structure1", "Structure4")
KERNELS = (
    ("random", 1),
    ("opinion_random", 1),
    ("opinion_random", 4),
    ("structure_random_l0", 1),
    ("structure_random_l0", 4),
)
RULES = ("hk", "deffuant")
EPS = (0.2, 0.4, 0.8)
STYLES = ("-", ":", "--", "-.", (0, (5, 1, 1, 1)))


def select(rows, **values):
    return [row for row in rows if all(row[key] == value for key, value in values.items())]


def one(rows, **values):
    hits = select(rows, **values)
    if len(hits) != 1:
        raise ValueError(f"expected one selected row, found {len(hits)}: {values}")
    return hits[0]


def decorate(axes, labels=None):
    for idx, ax in enumerate(np.asarray(axes, dtype=object).flat):
        title = ax.get_title()
        ax.set_title("")
        label = labels[idx] if labels is not None else chr(97 + idx)
        ax.set_title(f"({label}) {title}".rstrip(), loc="left", pad=4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.14, linewidth=0.4)
        ax.set_axisbelow(True)
        ax.yaxis.get_offset_text().set_x(0.15)
        if ax.get_xscale() == "log":
            ax.xaxis.set_minor_formatter(NullFormatter())


def save(fig, output, name):
    fig.savefig(output / (name + ".pdf"), dpi=300)
    fig.savefig(output / (name + ".png"), dpi=220)
    plt.close(fig)



def conditions():
    return [
        Line2D([], [], color=COLORS[idx], ls=ls, label=LABELS[idx] + " / " + label)
        for idx in (0, 2)
        for ls, label in (("-", "HK"), ("--", "Deffuant"))
    ]


def recommendation(tables, output, *, parameters=None):
    """Draw the selected response cohort with terminal-peak marker shapes."""
    from .rate_grid_plots import draw_recommendation

    fig, metadata = draw_recommendation(tables, parameters=parameters)
    save(fig, output, "recommendation")
    return metadata


def response_data(tables, *, parameters=None):
    """Select matched all-process means once and derive paired time factors and raw-energy gaps."""
    from .rate_grid_plots import COHORT_FIELDS, cohort_label, field, select_plot_cohort, tolerance_metadata

    if "conditional_energy_gaps" not in tables:
        raise ValueError("response factors require all-process conditional energy gaps; rerun analyze")
    gaps = tables["conditional_energy_gaps"]
    if any(row["comparison_scope"] != "all_processes_conditional_mean" for row in gaps):
        raise ValueError("response factors require all-process conditional means, not terminal peak subgroups")
    identity_fields = (*COHORT_FIELDS, "epsilon", "dynamics", "recommender", "steepness", "initial",
                       "initial_hash", "producer_cohort", "micro_producer", "pair_producer", "processes")

    def identity(row):
        return tuple(field(row, name) for name in identity_fields)

    # The all-process matched receipt identifies the release-clock cohorts.
    # Population-only release rows are not part of this prediction comparison.
    gap_identities = {identity(row) for row in gaps}
    candidates = [row for row in tables["conditional_means"]
                  if row["plateau_reference"] == "own_endpoint" and identity(row) in gap_identities]
    requested = dict(parameters or {})
    for name, preferred in (("population", 500), ("ratio", 2.), ("alpha", .02)):
        available = {field(row, name) for row in candidates}
        if name not in requested and len(available) > 1 and preferred in available:
            requested[name] = preferred
    rows, chosen = select_plot_cohort(candidates, requested, context="response factors")
    selected_identities = {identity(row) for row in rows}
    gap_rows = [row for row in gaps if identity(row) in selected_identities]
    epsilons = sorted({row["epsilon"] for row in rows})
    rules = [rule for rule in RULES if any(row["dynamics"] == rule for row in rows)]
    initials = sorted({row["initial"] for row in rows})
    laws_present = {(row["recommender"], row["steepness"]) for row in rows}
    laws = [law for law in KERNELS if law in laws_present] + sorted(laws_present - set(KERNELS))
    if not {("random", 1), ("opinion_random", 4)}.issubset(laws_present):
        raise ValueError("response factors require both Random and Opinion4 in the selected scientific cohort")
    policies = {row["window_policy"] for row in gap_rows}
    if len(policies) != 1:
        raise ValueError("response factors require one declared energy comparison window policy")
    policy, = policies
    horizons = sorted({row["comparison_horizon_tau"] for row in gap_rows})
    derived, errors = [], []
    for rule in rules:
        for initial in initials:
            for epsilon in epsilons:
                common = dict(epsilon=epsilon, dynamics=rule, initial=initial)
                baseline = one(rows, **common, recommender="random", steepness=1)
                opinion = one(rows, **common, recommender="opinion_random", steepness=4)
                for channel in ("node", "edge"):
                    value = opinion[channel + "_mean"] / baseline[channel + "_mean"]
                    prediction = opinion["pair_" + channel + "_mean"] / baseline["pair_" + channel + "_mean"]
                    derived.append(
                        {
                            **common,
                            "channel": channel,
                            "microscopic_factor": value,
                            "map_factor": prediction,
                            "opinion_area": opinion[channel + "_mean"],
                            "random_area": baseline[channel + "_mean"],
                            "opinion_map_area": opinion["pair_" + channel + "_mean"],
                            "random_map_area": baseline["pair_" + channel + "_mean"],
                        }
                    )
                for rec, exponent in laws:
                    for channel in ("node", "edge"):
                        errors.append(dict(one(gap_rows, **common, recommender=rec, steepness=exponent,
                                               channel=channel)))
    ratio_ranges = {
        f"{epsilon:g}": {
            channel: {
                source: [
                    min(
                        row[source + "_factor"]
                        for row in derived
                        if row["epsilon"] == epsilon and row["channel"] == channel
                    ),
                    max(
                        row[source + "_factor"]
                        for row in derived
                        if row["epsilon"] == epsilon and row["channel"] == channel
                    ),
                ]
                for source in ("microscopic", "map")
            }
            for channel in ("node", "edge")
        }
        for epsilon in epsilons
    }
    return derived, errors, {
        "selected_conditional_rows": len(rows),
        "ratio_rows": len(derived),
        "error_rows": len(errors),
        "ratio_ranges": ratio_ranges,
        "parameters": chosen,
        **tolerance_metadata(rows),
        "confidence_radii": epsilons,
        "dynamics_present": rules,
        "initial_states": initials,
        "process_counts": sorted({row["processes"] for row in rows}),
        "recommendation_laws": [list(law) for law in laws],
        "configurations_per_channel_and_epsilon": len(rules) * len(initials) * len(laws),
        "finite_error_rows": sum(bool(np.isfinite(row["relative_mean_absolute_gap"])) for row in errors),
        "error_metric": "relative_mean_absolute_gap",
        "stored_error_units": "fraction",
        "display_error_units": "percent",
        "comparison_scope": "all_processes_conditional_mean",
        "window_policy": policy,
        "comparison_horizons_tau": horizons,
        "comparison_horizon_range_tau": [min(horizons), max(horizons)],
        "selection": f"{cohort_label(chosen)}; N={chosen.get('population')}; r={chosen.get('ratio')}; alpha={chosen.get('alpha')}; {len(initials)} initial states; all processes retained without terminal peak selection",
    }


def response_factors(tables, output, *, parameters=None):
    derived, errors, metadata = response_data(tables, parameters=parameters)
    epsilons, rules = metadata["confidence_radii"], metadata["dynamics_present"]
    initials, laws = metadata["initial_states"], metadata["recommendation_laws"]
    policy = metadata["window_policy"]
    markers = ("o", "s", "D", "v", "^", "P", "X")
    initial_markers = {initial: markers[index % len(markers)] for index, initial in enumerate(initials)}
    window_caption = (
        "Each pair uses T=max(observed endpoints), holding the shorter curve at its last recorded value; "
        "this extension is not an observed tail. " if policy == "pair_max_last_value" else
        "Every comparison uses its explicitly recorded common observation window without extending either trajectory. "
    )
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.25), layout="constrained")
    for row in derived:
        ri = RULES.index(row["dynamics"])
        initial_index = initials.index(row["initial"])
        x = row["epsilon"] + (ri - 0.5) * 0.015 + (initial_index - (len(initials) - 1) / 2) * 0.006
        color = (COLORS[2], COLORS[4])[ri]
        ax = axes[0 if row["channel"] == "node" else 1]
        ax.plot(x, row["microscopic_factor"], initial_markers[row["initial"]], color=color, ms=3.2)
        ax.plot(x + 0.005, row["map_factor"], "x", color=color, ms=3.2)
    for ax, channel in zip(axes[:2], ("Node", "Edge")):
        ax.axhline(1, color=".45", ls=":", lw=0.7)
        ax.set(title=f"{channel} contrast", ylabel="Opinion4 / Random time")
    ranges: dict[str, dict[str, list[float | None]]] = {}
    for ax, channel in zip(axes[2:], ("node", "edge")):
        ranges[channel] = {}
        for epsilon in epsilons:
            members = [row for row in errors if row["epsilon"] == epsilon and row["channel"] == channel]
            expected = len(rules) * len(initials) * len(laws)
            if len(members) != expected:
                raise ValueError("energy-gap ranges require every selected matched initial-state configuration")
            values = []
            for x, item in zip(epsilon + np.linspace(-0.017, 0.017, len(members)), members):
                value = float(item["relative_mean_absolute_gap"])
                if not np.isfinite(value):
                    continue
                # Stored gaps and intervals are fractions; only the plotted
                # axis uses percentages. Each bootstrap resamples mean curves.
                value *= 100
                values.append(value)
                lower, upper = item["lower"], item["upper"]
                if lower is not None and upper is not None and np.isfinite([lower, upper]).all():
                    ax.vlines(x, 100 * lower, 100 * upper, color=".75", lw=.5)
                ax.plot(x, value, ".", color=".45", ms=2.4)
            if values:
                lo, hi = min(values), max(values)
                ax.vlines(epsilon, lo, hi, color=".25", lw=1.1)
                ax.plot([epsilon, epsilon], [lo, hi], "_", color=".25", ms=7)
                ranges[channel][f"{epsilon:g}"] = [lo, hi]
            else:
                ranges[channel][f"{epsilon:g}"] = [None, None]
        ax.set(title=f"{channel.capitalize()} energy gap", ylabel="Mean energy gap (%)", ylim=(0, None))
    for ax in axes:
        ax.set(xlabel=r"Confidence radius $\epsilon$", xticks=epsilons,
               xticklabels=[f"{epsilon:g}".removeprefix("0") for epsilon in epsilons],
               xlim=(min(epsilons) - .05, max(epsilons) + .05))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    decorate(axes)
    handles = [Line2D([], [], color=(COLORS[2], COLORS[4])[RULES.index(rule)],
                      label="HK" if rule == "hk" else "Deffuant") for rule in rules]
    handles += [
        Line2D([], [], color=".3", marker=initial_markers[initial], ls="none", label=f"Initial {initial}")
        for initial in initials
    ]
    handles.append(Line2D([], [], color=".3", marker="x", ls="none", label="Measure map"))
    fig.legend(handles=handles, loc="outside lower center", ncol=min(5, len(handles)), frameon=False)
    save(fig, output, "response_factors")
    write_dict_rows(output / "response_factors.csv", derived)
    write_dict_rows(output / "energy_prediction_errors.csv", errors)
    return {
        **metadata,
        "normalized_energy_gap_ranges_percent": ranges,
        "error_table": "energy_prediction_errors.csv",
        "uncertainty": "release-time ratios are point estimates; energy-gap thin bars are conditional mean-curve bootstrap intervals; dark bars span the selected configuration point estimates, not confidence intervals",
        "caption": "Matched recommendation response factors (a,b) retain the Opinion4/Random ratios of finite-window integrated energy-relaxation times, using each curve's own endpoint reference. Panels c,d show normalized L1 differences between each all-process conditional microscopic mean energy curve and its deterministic prediction, divided by T times the microscopic mean's initial energy. No independently estimated plateau is subtracted for these differences. "
        + window_caption + "Stored gaps and intervals are fractions, displayed as percentages. Thin gray intervals resample complete process mean curves within the fixed initial state; dark bars span the selected configuration point estimates, not uncertainty intervals. These comparisons describe finite-window trajectory discrepancies rather than error against a known exact solution.",
    }


def selected_outcomes(tables):
    terminal = select(tables["population_outcomes"], epsilon=0.4, tau=120)
    if len(terminal) != 256:
        raise ValueError("terminal outcome selection must contain all 256 central-confidence processes")
    keys = ("dynamics", "recommender", "steepness", "population", "initial")
    all_keys = [(*[row[key] for key in keys], row["branch"]) for row in terminal]
    if len(set(all_keys)) != len(all_keys):
        raise ValueError("terminal outcome selection contains duplicate processes")
    for group in {identity[:-1] for identity in all_keys}:
        if {identity[-1] for identity in all_keys if identity[:-1] == group} != {0, 1, 2, 3}:
            raise ValueError("each initial state must retain all four processes")
    near = [row for row in terminal if row["near_consensus_1e8"] in (True, "True")]
    groups = sorted(
        {tuple(row[key] for key in keys) for row in near},
        key=lambda group: (group[1] != "random", group[0] != "hk", *group),
    )
    outcomes = []
    for group in groups:
        common = dict(zip(keys, group))
        processes = sorted(select(terminal, **common), key=lambda row: row["branch"])
        if len(processes) != 4:
            raise ValueError("each selected initial state must retain all four processes")
        for item in processes:
            prediction = one(
                tables["micro_branches"],
                **common,
                branch=item["branch"],
                epsilon=0.4,
                ratio=2,
                bins=161,
                quadrature=33,
                horizon_tau=120,
            )
            if not np.isclose(item["variance"], prediction["micro_variance"], rtol=1e-12, atol=1e-30):
                raise ValueError("terminal outcome and matched-branch variance disagree")
            outcomes.append(
                {
                    **common,
                    "branch": item["branch"],
                    "micro_variance": item["variance"],
                    "map_variance": prediction["pair_variance"],
                    "near_consensus": item["near_consensus_1e8"],
                }
            )
    return groups, outcomes


def structure(tables, output):
    rows = select(tables["population_structure"], epsilon=0.2, tau=120)
    groups, outcomes = selected_outcomes(tables)
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), width_ratios=(1, 1, 1.12), layout="constrained")
    for ax, metric, title, ylabel, boundary in zip(
        axes[:2],
        ("opinion_variance", "excess_concordance"),
        ("Opinion differentiation", "Preferential pairing"),
        ("Mean opinion variance", "Mean excess concordance"),
        (1e-4, 0),
    ):
        for idx in (0, 2):
            rec, exponent = KERNELS[idx]
            for rule, ls in zip(RULES, ("-", "--")):
                rs = sorted(
                    select(rows, metric=metric, dynamics=rule, recommender=rec, steepness=exponent),
                    key=lambda row: row["population"],
                )
                ns = [row["population"] for row in rs]
                ax.fill_between(
                    ns, [row["lower"] for row in rs], [row["upper"] for row in rs], color=COLORS[idx], alpha=0.10
                )
                ax.plot(
                    ns,
                    [row["mean"] - row["signed_bias"] for row in rs],
                    "s" + ls,
                    color=COLORS[idx],
                    mfc="white",
                    ms=3.8,
                    lw=0.7,
                )
                ax.plot(ns, [row["mean"] for row in rs], "o" + ls, color=COLORS[idx], ms=2.8, zorder=3)
        ax.axhline(boundary, color=".4", ls=":", lw=0.7)
        ax.set(
            title=title,
            ylabel=ylabel,
            xlabel=r"Population $N$",
            xscale="log",
            xticks=(250, 500, 1000, 2000),
            xticklabels=("250", "500", "1000", "2000"),
        )
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_ylim(bottom=min(-0.01, ax.get_ylim()[0]))
    labels = []
    keys = ("dynamics", "recommender", "steepness", "population", "initial")
    for j, group in enumerate(groups):
        common = dict(zip(keys, group))
        rs = sorted(select(outcomes, **common), key=lambda row: row["branch"])
        color = COLORS[0 if common["recommender"] == "random" else 2]
        offsets = np.linspace(-0.21, 0.09, 4)
        for offset, item in zip(offsets, rs):
            axes[2].plot(j + offset, item["micro_variance"], "o", color=color, ms=3.1)
            if len(groups) <= 6:
                axes[2].annotate(
                    f"{int(item['branch'])}",
                    (j + offset, item["micro_variance"]),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                )
        predictions = {item["map_variance"] for item in rs}
        if len(predictions) != 1:
            raise ValueError("repeated processes from one initial state must share one prediction")
        axes[2].plot(j + 0.23, predictions.pop(), "s", mfc="white", color=color, ms=4.3)
        rule = "HK" if common["dynamics"] == "hk" else "Deffuant"
        law = "Random" if common["recommender"] == "random" else "Opinion4"
        labels.append(f"{rule}\n{law}\n$N={common['population']:g}$\n$i={common['initial']:g}$")
    if not groups:
        axes[2].text(
            0.5,
            0.5,
            "No near-consensus processes\nin the 256-process ensemble",
            transform=axes[2].transAxes,
            ha="center",
            va="center",
            fontsize=7,
        )
    tick_positions = list(range(len(groups)))
    if len(groups) > 6:
        tick_positions = sorted(set(np.linspace(0, len(groups) - 1, 6, dtype=int)))
        labels = [str(i + 1) for i in tick_positions]
        axes[2].set_xlabel("Initial-state group (see exported table)")
    axes[2].axhline(0, color=".4", ls=":", lw=0.7)
    axes[2].set(
        title="Same initial state",
        ylabel="Terminal opinion variance",
        xticks=tick_positions,
        xticklabels=labels,
        xlim=(-0.4, max(0.5, len(groups) - 0.5)),
        ylim=(
            -0.008,
            max(0.20, 1.12 * max((max(r["micro_variance"], r["map_variance"]) for r in outcomes), default=0)),
        ),
    )
    axes[2].yaxis.set_major_locator(MaxNLocator(4))
    decorate(axes)
    handles = conditions() + [
        Line2D([], [], color=".3", ls="none", marker=m, mfc=fill, label=label)
        for m, fill, label in (("o", ".3", "Microscopic"), ("s", "white", "Measure map"))
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    save(fig, output, "structure")
    write_dict_rows(
        output / "selected_process_outcomes.csv",
        outcomes,
        fields=(*keys, "branch", "micro_variance", "map_variance", "near_consensus"),
    )
    group_rows = [dict(group=index + 1, **dict(zip(keys, values))) for index, values in enumerate(groups)]
    write_dict_rows(output / "selected_initial_groups.csv", group_rows, fields=("group", *keys))
    return {
        "structure_selection": "epsilon=0.2; r=2; tau=120; all four population sizes",
        "outcome_selection": "all epsilon=.4 initial-state groups containing any near-consensus process at tau=120; all four processes per selected state; no required number of near-consensus outcomes",
        "selected_initial_groups": len(groups),
        "selected_processes": len(outcomes),
        "near_consensus_processes": sum(row["near_consensus"] in (True, "True") for row in outcomes),
        "uncertainty": "existing exploratory 95% whole-initial-group bootstrap intervals in a,b; raw process values in c",
        "caption": f"Collective structure at epsilon=.2 (a,b), and all {len(outcomes)} processes in the {len(groups)} epsilon=.4 initial-state groups containing near-consensus outcomes (c). Where shown, point labels are process indices; each group's hollow square is its matched prediction. Group identities are exported with the figure. An empty panel records the absence of near-consensus outcomes.",
    }


def variability(tables, output):
    rows = select(tables["population_variation"], population=2000, tau=120)
    components = ("process_variance", "initial_variance_corrected", "conditional_bias_squared_corrected")
    labels = (r"Process variance $W$", r"Initial-state variation $I$", r"Residual $\widehat{\mathrm{Err}}_{\rm mean}$")
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.45), sharex=True, layout="constrained")
    for row, metric, title in zip(axes, ("node_cdf", "edge_cdf"), ("Node", "Joint edge")):
        for ax, component, label, name in zip(row, components, labels, ("process", "initial", "prediction")):
            extent: list[float] = []
            for idx in (0, 2):
                rec, exponent = KERNELS[idx]
                for rule, ls in zip(RULES, ("-", "--")):
                    rs = sorted(
                        select(rows, metric=metric, dynamics=rule, recommender=rec, steepness=exponent),
                        key=lambda item: item["epsilon"],
                    )
                    xs = [item["epsilon"] for item in rs]
                    ax.plot(xs, [item[component] for item in rs], "o" + ls, color=COLORS[idx])
                    ax.fill_between(
                        xs,
                        [item[component + "_loio_min"] for item in rs],
                        [item[component + "_loio_max"] for item in rs],
                        color=COLORS[idx],
                        alpha=0.10,
                    )
                    extent.extend(item[component + suffix] for item in rs for suffix in ("", "_loio_min", "_loio_max"))
            ax.axhline(0, color=".5", lw=0.6)
            ax.set(
                title=title + " / " + name, ylabel=label, xticks=EPS, xticklabels=(".2", ".4", ".8"), xlim=(0.16, 0.84)
            )
            ax.set_yscale("symlog", linthresh=1e-4)
            ax.set_ylim(min(0, min(extent)) * 1.2 - 3e-6, max(extent) * 1.25)
    for ax in axes[-1]:
        ax.set_xlabel(r"Confidence radius $\epsilon$")
    decorate(axes)
    fig.legend(handles=conditions(), loc="outside lower center", ncol=4, frameon=False)
    save(fig, output, "variability")
    selected = [row for row in rows if row["metric"] in ("node_cdf", "edge_cdf")]
    return {
        "selection": "N=2000; r=2; tau=120; all three confidence radii",
        "selected_rows": len(selected),
        "components": list(components),
        "uncertainty": "existing leave-one-initial-out extrema; not confidence intervals",
        "signed_estimates": "All raw signed estimates and LOIO bounds retained; symlog linthresh=1e-4",
        "interpretation": "I measures initial-state variation separately; matched prediction MSE=W+Err_mean excludes I",
        "caption": "Node and joint-edge CDF process variation W, corrected initial-state variation I, and corrected conditional-mean prediction residual at N=2000. Shading is LOIO sensitivity, not a confidence interval; signed estimates are retained. I is separate from the matched prediction-error identity.",
    }


def render(tables, output, *, include=None):
    """Render every selected layout whose validated tables are supplied."""
    settings: dict[Any, Any] = dict(plt.rcParamsDefault)
    settings.pop("backend", None)
    settings.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.6,
            "lines.linewidth": 0.85,
            "lines.markersize": 3.0,
            "lines.markeredgewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
        }
    )
    output.mkdir(parents=True, exist_ok=True)
    figures = {}
    with plt.rc_context(settings):
        if all(name in tables for name in ("mean_release", "recommendation")) and (
            include is None or "recommendation" in include
        ):
            figures["recommendation"] = recommendation(tables, output)
        if "conditional_means" in tables and (include is None or "response_factors" in include):
            figures["response_factors"] = response_factors(tables, output)
        if all(
            name in tables for name in ("population_structure", "population_outcomes", "micro_branches")
        ) and (include is None or "structure" in include):
            figures["structure"] = structure(tables, output)
        if "population_variation" in tables and (include is None or "variability" in include):
            figures["variability"] = variability(tables, output)
        if include is None or "matched" in include:
            from . import matched_figures

            required = (matched_figures.CURVES, matched_figures.AREAS)
            if all(name in tables for name in required):
                figures["matched"] = matched_figures.render(tables, output)
            elif include is not None or all(name in tables for name in ("conditional_means", "matched_curves")):
                raise ValueError("matched layout requires all-process energy curves and release-area statistics; rerun analyze")
    return figures
