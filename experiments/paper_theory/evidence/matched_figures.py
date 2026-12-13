"""Method-aware matched comparisons, stratified by recorded terminal peak count."""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common.plotting.figures import save
from common.io.tables import write_dict_rows

from .figure_style import COLORS, LABELS, RULES, publication_style
from .protocol import KERNELS
from .solver_observations import method_identity, method_name

CURVES = "matched_curves_by_peaks"
GAPS = "matched_energy_gaps_by_peaks"
CATEGORIES = ("same_peaks", "different_peaks", "unknown")
TITLES = {"same_peaks": "Same terminal peak count", "different_peaks": "Different terminal peak counts",
          "unknown": "Terminal peak count unavailable"}
METHODS = ("measure", "measure_moving")
METHOD_LABELS = {"measure": "Fixed measure", "measure_moving": "Moving measure"}
METHOD_STYLES = {"measure": (":", "--"), "measure_moving": ("-", "-.")}


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _matches(row, selection):
    return all(row.get(name) == value or (np.isfinite(_number(row.get(name)))
               and _number(row.get(name)) == _number(value)) for name, value in selection.items())


def _identity(row):
    """Keep initial state and both producer identities in every plotted cohort."""
    return (
        row["dynamics"], row["recommender"], _number(row["steepness"]),
        str(row["initial_hash"]), str(row.get("producer_cohort", "")),
        str(row.get("micro_producer", "")), str(row.get("pair_producer", "")),
        method_identity(row), row["peak_agreement"],
    )


def _selected(tables, parameters, representation):
    selection = {"epsilon": .4, **(parameters or {})}
    moving_selection = {name: selection.pop(name) for name in tuple(selection) if name.startswith("moving_")}
    representation = moving_selection.get("moving_representation_version", representation)
    moving_selection["moving_representation_version"] = representation

    def eligible(row):
        return (_matches(row, selection) and method_name(row) in METHODS
                and (method_name(row) == "measure" or _matches(row, moving_selection)))

    for name in (CURVES, GAPS):
        if name not in tables:
            raise ValueError(f"matched peak comparisons require {name}; run analysis first")
    if "bins" in selection:
        grid_selection = "explicit"
    else:
        grids = {_number(row["bins"]) for name in (CURVES, GAPS) for row in tables[name] if eligible(row)}
        if 241 in grids:
            selection["bins"], grid_selection = 241, "preferred_241"
        elif len(grids) == 1:
            selection["bins"], grid_selection = next(iter(grids)), "only_recorded_grid"
        elif grids:
            raise ValueError("matched plot selection contains multiple grids without B=241; select bins explicitly")
        else:
            raise ValueError("no matched peak comparison rows match the requested physical parameters and representation")
    selected = []
    for name in (CURVES, GAPS):
        rows = [row for row in tables[name] if eligible(row)]
        if any(row.get("peak_agreement") not in CATEGORIES for row in rows):
            raise ValueError("matched comparisons have an unsupported peak-agreement category")
        selected.append(rows)
    curves, gaps = selected
    if curves and not gaps:
        raise ValueError("no matched energy-gap rows match the selected energy curves; rerun analysis")
    for row in gaps:
        if any(name not in row for name in ("node_gap", "node_lower", "node_upper", "edge_gap", "edge_lower", "edge_upper")):
            raise ValueError("matched energy gaps require point estimates and bootstrap bounds; rerun analysis")
        if (row.get("metric") != "relative_mean_absolute_gap" or row.get("window_policy") != "pair_max_last_value"
                or row.get("reference") != "conditional_microscopic_mean"):
            raise ValueError("matched energy gaps require normalized L1 of the conditional microscopic mean")
        for channel in ("node", "edge"):
            mean, low, high = (_number(row[channel + suffix]) for suffix in ("_gap", "_lower", "_upper"))
            if any(value < 0 for value in (mean, low, high)) or np.isfinite(low) != np.isfinite(high) or low > high:
                raise ValueError("matched energy-gap estimates and intervals must be nonnegative and ordered")
    # Multiple physical windows or observation protocols require an explicit
    # selection rather than silently pooling a second experimental coordinate.
    for name in ("population", "alpha", "ratio", "quadrature", "dt", "horizon", "degree",
                 "recommendations", "opinion_tolerance", "record_tau"):
        values = {_number(row[name]) for row in (*curves, *gaps) if name in row}
        if len(values) > 1:
            raise ValueError(f"matched plot selection contains multiple {name} values; select that parameter")
    if not curves and not gaps:
        raise ValueError("no matched peak comparison rows match the requested physical parameters and representation")
    for name in ("moving_supports_per_bin", "moving_hk_closure", "moving_structure_mode"):
        values = {row.get(name) for row in (*curves, *gaps) if method_name(row) == "measure_moving"}
        if len(values) > 1:
            raise ValueError(f"matched plot selection contains multiple {name} values; select that moving parameter")
    gap_ids = [_identity(row) for row in gaps]
    if len(set(gap_ids)) != len(gap_ids):
        raise ValueError("duplicate matched conditional energy-gap cohort")
    curve_ids = [(_identity(row), row["channel"], _number(row["tau"])) for row in curves]
    if len(set(curve_ids)) != len(curve_ids):
        raise ValueError("duplicate matched energy observation at one cohort/time")
    return {**selection, **moving_selection}, curves, gaps, representation, grid_selection


def _law_keys(rows):
    present = {(str(row["recommender"]), _number(row["steepness"])) for row in rows}
    ordered = [key for key in KERNELS if key in present]
    return [*ordered, *sorted(present - set(ordered))]


def _law_style(key):
    if key in KERNELS:
        index = KERNELS.index(key)
        return COLORS[index], LABELS[index]
    return ".35", f"{key[0]} ({key[1]:g})"


def _decorate(axes):
    for index, ax in enumerate(np.asarray(axes).ravel()):
        title = ax.get_title()
        ax.set_title("")
        ax.set_title(f"({chr(97 + index)}) " + title, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.14, linewidth=.4)


def _count(row):
    return f"{int(_number(row.get('peak_group_processes', row.get('processes'))))}/{int(_number(row['total_processes']))}"


def _empty(ax, category):
    message = "No recorded peak classification" if category == "unknown" else "No processes in this group"
    ax.text(.5, .5, message, transform=ax.transAxes, ha="center", va="center", color=".4")


def _gap_panels(gaps, output, categories, name):
    fig, axes = plt.subplots(2, len(categories), figsize=(7.1, 4.65), squeeze=False, layout="constrained")
    laws = _law_keys(gaps)
    initial_ids = sorted({str(row["initial_hash"]) for row in gaps})
    initial_labels = {identity: f"{_number(next(row['initial'] for row in gaps if str(row['initial_hash']) == identity)):g}"
                      for identity in initial_ids}
    positions = {(rule, identity): index for index, (rule, identity) in enumerate(
        (rule, identity) for rule in RULES for identity in initial_ids)}
    span = max(1, len(positions))
    for column, category in enumerate(categories):
        rows = [row for row in gaps if row["peak_agreement"] == category]
        for index, channel in enumerate(("node", "edge")):
            ax = axes[index, column]
            values: list[float] = []
            for row in rows:
                law = (str(row["recommender"]), _number(row["steepness"]))
                color, _ = _law_style(law)
                method = method_name(row)
                offset = (positions[(row["dynamics"], str(row["initial_hash"]))] - (span - 1) / 2) * (.58 / span)
                x = laws.index(law) + offset + (-.035 if method == "measure" else .035)
                mean, low, high = (100 * _number(row[field]) for field in
                    (channel + "_gap", channel + "_lower", channel + "_upper"))
                initial = initial_ids.index(str(row["initial_hash"]))
                marker = ("o", "s", "D", "v")[initial % 4]
                fill = color if row["dynamics"] == "hk" else "white"
                if np.isfinite(mean):
                    if np.isfinite(low) and np.isfinite(high):
                        ax.vlines(x, low, high, color=color, linewidth=.6, alpha=.7)
                    ax.plot(x, mean, marker, color=color, mfc=fill, ms=4.5)
                    # One gap estimate has coincident identity symbols: the
                    # outer shape/fill retains initial state and update rule,
                    # while the inner symbol identifies its prediction method.
                    ax.plot(x, mean, "x" if method == "measure" else "+", color=".15", ms=2.8, mew=.65)
                    values.extend(value for value in (mean, low, high) if np.isfinite(value))
                else:
                    ax.text(x, .03, "n/a", transform=ax.get_xaxis_transform(), ha="center", fontsize=5.5, color=".4")
            if not rows:
                _empty(ax, category)
            elif values:
                if min(values) > 0:
                    ax.set_yscale("log")
                else:
                    ax.set_yscale("symlog", linthresh=max(1e-6, max(abs(value) for value in values) * 1e-4))
            ax.set(ylabel=channel.capitalize() + " energy gap (%)", title=TITLES[category] if index == 0 else "",
                   xticks=range(len(laws)), xticklabels=[_law_style(law)[1] for law in laws],
                   xlim=(-.45, max(len(laws) - .55, .45)))
            if index == 0:
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel("Recommendation law")
    _decorate(axes)
    available = {method_name(row) for row in gaps}
    handles = [Line2D([], [], color=".3", marker=marker, ls="none", label=METHOD_LABELS[method] + " gap")
               for method, marker in (("measure", "x"), ("measure_moving", "+")) if method in available]
    handles.extend(Line2D([], [], color=".3", marker=("o", "s", "D", "v")[i % 4], ls="none",
                          label="Microscopic initial " + initial_labels[identity]) for i, identity in enumerate(initial_ids))
    handles.extend(Line2D([], [], color=".3", marker="o", ls="none", mfc=fill, label=label)
                   for rule, fill, label in (("hk", ".3", "HK"), ("deffuant", "white", "Deffuant"))
                   if any(row["dynamics"] == rule for row in gaps))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    save(fig, output / name)


def _energy_panels(curves, gaps, output, category):
    records = [row for row in curves if row["peak_agreement"] == category]
    initial_ids = sorted({str(row["initial_hash"]) for row in records})
    pages = []
    if not initial_ids:
        initial_ids = [""]
    for start in range(0, len(initial_ids), 2):
        initials = initial_ids[start:start + 2]
        columns = [(rule, identity) for rule in RULES for identity in initials]
        fig, axes = plt.subplots(2, len(columns), figsize=(7.1, 4.55), squeeze=False, layout="constrained")
        grouped: dict[tuple, list[dict]] = defaultdict(list)
        for row in records:
            grouped[(_identity(row), row["channel"])].append(row)
        for column, (rule, identity) in enumerate(columns):
            selected = [row for row in records if row["dynamics"] == rule and str(row["initial_hash"]) == identity]
            count_rows = [row for row in gaps if row["peak_agreement"] == category
                          and row["dynamics"] == rule and str(row["initial_hash"]) == identity]
            notes = []
            for law in _law_keys(count_rows):
                _, label = _law_style(law)
                counts = [METHOD_LABELS[method_name(row)].split()[0][0] + "=" + _count(row)
                          for row in count_rows if (row["recommender"], _number(row["steepness"])) == law]
                notes.append(label.replace("Opinion", "O").replace("Structure", "S") + " " + ", ".join(counts))
            for index, channel in enumerate(("node", "edge")):
                ax = axes[index, column]
                cohorts = {_identity(row) for row in selected}
                for cohort in sorted(cohorts, key=repr):
                    rows = sorted(grouped[(cohort, channel)], key=lambda row: _number(row["tau"]))
                    if not rows:
                        continue
                    first = rows[0]
                    color, _ = _law_style((first["recommender"], _number(first["steepness"])))
                    microscopic, prediction = METHOD_STYLES[method_name(first)]
                    time = [_number(row["tau"]) for row in rows]
                    ax.fill_between(time, [_number(row["lower"]) for row in rows],
                                    [_number(row["upper"]) for row in rows], color=color, alpha=.08, linewidth=0)
                    ax.plot(time, [_number(row["mean"]) for row in rows], color=color, ls=microscopic)
                    ax.plot(time, [_number(row["pair"]) for row in rows], color=color, ls=prediction)
                if not selected:
                    _empty(ax, category)
                else:
                    maximum = max(_number(row["tau"]) for row in selected)
                    ax.set_xscale("symlog", linthresh=1)
                    ax.set_xlim(0, maximum)
                symbol = r"\rho" if channel == "node" else "E"
                ax.set_ylabel(rf"$\mathcal{{U}}_{symbol}/\mathcal{{E}}_\star$")
                if index == 0:
                    ax.set_title(("HK" if rule == "hk" else "Deffuant") + " / Xi0=" + (identity[:8] or "unavailable"))
                    ax.tick_params(axis="x", labelbottom=False)
                    if notes:
                        ax.text(.02, .03, "\n".join(notes), transform=ax.transAxes, fontsize=5.5,
                                va="bottom", bbox={"facecolor": "white", "alpha": .7, "edgecolor": "none", "pad": 1})
                else:
                    ax.set_xlabel(r"Scaled time $\tau$")
        _decorate(axes)
        handles = [Line2D([], [], color=COLORS[i], label=LABELS[i]) for i, law in enumerate(KERNELS)
                   if law in _law_keys(records)]
        available = {method_name(row) for row in records}
        handles += [Line2D([], [], color=".3", ls=style, label=label) for method, style, label in (
            ("measure", ":", "Microscopic / fixed subgroup"), ("measure", "--", "Fixed measure"),
            ("measure_moving", "-", "Microscopic / moving subgroup"), ("measure_moving", "-.", "Moving measure"))
            if method in available]
        fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
        fig.suptitle(TITLES[category])
        name = "matched_" + category + (f"_{start // 2 + 1:02d}" if start else "")
        save(fig, output / name)
        pages.append(name)
    return pages


def render(tables, output, *, parameters=None, representation="moving_moment_v1"):
    """Render classified subsets without calculating peaks or running a solver."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selection, curves, gaps, representation, grid_selection = _selected(tables, parameters, representation)
    files = ["matched"]
    with plt.rc_context(publication_style()):
        _gap_panels(gaps, output, CATEGORIES[:2], "matched")
        for category in CATEGORIES:
            if category != "unknown" or any(row["peak_agreement"] == category for row in (*curves, *gaps)):
                files.extend(_energy_panels(curves, gaps, output, category))
    group_rows = [dict(row, opinion_method=method_name(row)) for row in gaps]
    columns = list(dict.fromkeys(key for row in group_rows for key in row))
    write_dict_rows(output / "matched_peak_groups.csv", group_rows, fields=columns)
    methods = sorted({method_name(row) for row in (*curves, *gaps)})
    result = {
        "parameters": selection, "moving_representation_version": representation,
        "grid_selection": grid_selection,
        "metric": "relative_mean_absolute_gap", "metric_units": "percent", "display_scale": 100.,
        "point_definition": "normalized_L1_of_conditional_microscopic_mean_and_prediction",
        "bootstrap_unit": "whole_conditional_mean_energy_curve", "window_policy": "pair_max_last_value",
        "gap_table": GAPS, "stored_gap_units": "fraction",
        "methods_present": methods, "methods_missing": sorted(set(METHODS) - set(methods)),
        "categories": {category: {"gap_groups": sum(row["peak_agreement"] == category for row in gaps),
                                   "curve_rows": sum(row["peak_agreement"] == category for row in curves)}
                       for category in CATEGORIES},
        "figures": files, "counts_table": "matched_peak_groups.csv",
        "files": [stem + suffix for stem in files for suffix in (".pdf", ".png")]
                 + ["matched_peak_groups.csv", "matched.txt", "matched_plot_manifest.json"],
        "peak_bases": sorted({str(row.get(name, "")) for row in (*curves, *gaps)
                              for name in ("micro_terminal_peak_basis", "pair_terminal_peak_basis")}),
        "caption": "Matched microscopic and deterministic measure predictions at the selected physical parameters. "
                   "The main panels separate equal and unequal recorded terminal peak counts. Each point is the "
                   "time-averaged absolute energy gap between the conditional microscopic mean energy curve and its "
                   "deterministic prediction, divided by that microscopic mean's initial energy. Values are stored as "
                   "fractions and multiplied by 100 only for percent display. Each bootstrap resamples microscopic "
                   "processes, forms their complete conditional mean curve, and recalculates this gap; intervals are "
                   "bootstrap intervals for the gap of that mean, not a mean of individual-trajectory errors or "
                   "unconditional population uncertainty. No terminal plateau is subtracted. The comparison ends at "
                   "the later recorded endpoint, with the shorter curve held at its last recorded value. This "
                   "last-value extension is a user-specified approximation, not an observed continuation. "
                   "Each method uses its own classified microscopic process subset, which can differ between "
                   "fixed and moving predictions. Outer marker shape denotes initial state and fill denotes the "
                   "update rule; the coincident inner x/+ identifies fixed/moving gap estimates at the same point. "
                   "Subset/total counts and full initial/producer identities, gap fractions and bootstrap bounds "
                   "are retained in matched_peak_groups.csv; subset counts also appear in the raw-energy panels. "
                   "The raw-energy pages display microscopic curves and pointwise bands on their recorded grid; "
                   "deterministic curves are linearly interpolated onto that grid, holding the last value where "
                   "it extends beyond the prediction's recorded endpoint. Gap integrals instead use both original "
                   "time grids and their explicitly recorded comparison window. Empty "
                   "groups are shown as no observations. Legacy microscopic peak counts may use the recorded "
                   "piecewise-uniform cell distribution, explicitly identified by basis and original grid; they "
                   "are not relabeled as counts from continuous opinions. Peak labels refer to each recorded "
                   "endpoint, not an inferred endpoint of a held tail. Unknown counts are kept separately; n/a marks "
                   "an undefined normalized gap. A single-process point remains visible without a bootstrap interval.",
    }
    (output / "matched.txt").write_text(result["caption"] + "\n", encoding="utf-8")
    (output / "matched_plot_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
