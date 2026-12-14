"""Matched all-process energy curves and residual-energy release areas."""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.axes import Axes

from common.io.tables import write_dict_rows
from common.plotting.figures import save

from .figure_style import COLORS, LABELS, RULES, publication_style
from .protocol import KERNELS
from .solver_observations import PHYSICAL, method_identity, method_name

CURVES = "matched_curves"
AREAS = "conditional_means"
METHODS = ("measure", "measure_moving")
METHOD_LABELS = {"measure": "Fixed-grid", "measure_moving": "Moving-support"}
METHOD_STYLES = {"measure": "--", "measure_moving": "-."}
PRODUCERS = ("producer_cohort", "micro_producer", "pair_producer")
SPECIFICATIONS = ("initial_specification", "request_specification")
SOURCE_FIELDS = ("initial_hash", "process_seeds", "processes")
MICRO_AREAS = tuple(channel + suffix for channel in ("node", "edge") for suffix in ("_mean", "_lower", "_upper"))


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _matches(row, selection):
    return all(row.get(name) == value or (np.isfinite(_number(row.get(name)))
               and _number(row.get(name)) == _number(value)) for name, value in selection.items())


def _physical_identity(row):
    """All frozen scientific coordinates participate in the table join."""
    return tuple(str(row[name]) if name in ("dynamics", "recommender") else _number(row[name])
                 for name in PHYSICAL)


def _family(row):
    return (_physical_identity(row), _number(row["initial"]),
            *(row.get(name) or "" for name in SPECIFICATIONS))


def _identity(row):
    return (_family(row), method_identity(row), *(row.get(name) or "" for name in PRODUCERS))


def _selected(tables, parameters, representation):
    selection = {"epsilon": .4, **(parameters or {})}
    moving_selection = {name: selection.pop(name) for name in tuple(selection) if name.startswith("moving_")}
    representation = moving_selection.get("moving_representation_version", representation)
    moving_selection["moving_representation_version"] = representation

    def eligible(row):
        return (_matches(row, selection) and method_name(row) in METHODS
                and (method_name(row) == "measure" or _matches(row, moving_selection)))

    for name in (CURVES, AREAS):
        if name not in tables:
            raise ValueError(f"matched comparisons require {name}; run analysis first")
    if "bins" in selection:
        grid_selection = "explicit"
    else:
        grids = {_number(row["bins"]) for name in (CURVES, AREAS) for row in tables[name] if eligible(row)
                 and (name == CURVES or row["plateau_reference"] == "own_endpoint")}
        if 241 in grids:
            selection["bins"], grid_selection = 241, "preferred_241"
        elif len(grids) == 1:
            selection["bins"], grid_selection = next(iter(grids)), "only_recorded_grid"
        elif grids:
            raise ValueError("matched plot selection contains multiple grids without B=241; select bins explicitly")
        else:
            raise ValueError("no matched comparison rows match the requested physical parameters and representation")
    curves = [row for row in tables[CURVES] if eligible(row)]
    areas = [row for row in tables[AREAS] if eligible(row) and row["plateau_reference"] == "own_endpoint"]
    if not curves or not areas:
        raise ValueError("matched comparisons require both all-process energy curves and own-endpoint release areas")
    for row in areas:
        required = (*MICRO_AREAS, "pair_node_mean", "pair_edge_mean", *SOURCE_FIELDS)
        if any(name not in row for name in required):
            raise ValueError("matched release areas require micro/prediction estimates, bootstrap bounds and source identities")
        for channel in ("node", "edge"):
            low, high = (_number(row[channel + suffix]) for suffix in ("_lower", "_upper"))
            if np.isfinite(low) != np.isfinite(high) or low > high:
                raise ValueError("matched release-area intervals must have paired finite bounds in increasing order")
        if not row["initial_hash"] or not row["process_seeds"]:
            raise ValueError("matched release areas require complete microscopic source identities")
        count = _number(row["processes"])
        if not np.isfinite(count) or count < 1 or count != int(count):
            raise ValueError("matched process counts must be positive integers")
    for name in ("population", "alpha", "ratio", "quadrature", "dt", "horizon", "degree",
                 "recommendations", "opinion_tolerance", "record_tau"):
        distinct = {_number(row[name]) for row in (*curves, *areas)}
        if len(distinct) > 1:
            raise ValueError(f"matched plot selection contains multiple {name} values; select that parameter")
    for name in ("moving_supports_per_bin", "moving_hk_closure", "moving_structure_mode"):
        distinct = {row.get(name) for row in (*curves, *areas) if method_name(row) == "measure_moving"}
        if len(distinct) > 1:
            raise ValueError(f"matched plot selection contains multiple {name} values; select that moving parameter")
    area_lookup = {}
    for row in areas:
        key = _identity(row)
        if key in area_lookup:
            raise ValueError("duplicate matched conditional release-area cohort")
        area_lookup[key] = row
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    observations = set()
    for row in curves:
        if row["channel"] not in ("node", "edge"):
            raise ValueError("unsupported matched energy channel")
        identity, key = _identity(row), (_identity(row), row["channel"])
        if identity not in area_lookup:
            raise ValueError("matched energy curves lack an exact physical/method/producer area-table match")
        area = area_lookup[identity]
        if _number(row["processes"]) != _number(area["processes"]):
            raise ValueError("matched curve and release-area process counts differ")
        at = _number(row["tau"])
        if (key, at) in observations:
            raise ValueError("duplicate matched energy observation at one cohort/time")
        observations.add((key, at))
        grouped[key].append(row)
    if set(grouped) != {(identity, channel) for identity in area_lookup for channel in ("node", "edge")}:
        raise ValueError("matched release areas lack exact physical/method/producer node and edge energy curves")
    families: dict[tuple, dict] = {}
    for (identity, channel), rows in grouped.items():
        rows.sort(key=lambda row: _number(row["tau"]))
        area = area_lookup[identity]
        values = np.asarray([[_number(row[name]) for name in ("tau", "mean", "lower", "upper", "pair")]
                             for row in rows])
        if (not np.isfinite(values).all() or values[0, 0] != 0 or np.any(np.diff(values[:, 0]) <= 0)
                or np.any(values[:, 2] > values[:, 3])):
            raise ValueError("matched energy curves require finite ordered observations starting at zero")
        family = families.setdefault(_family(area), {"source": area, "channels": defaultdict(dict)})
        source = family["source"]
        if (any(source[name] != area[name] for name in SOURCE_FIELDS)
                or (source.get("micro_producer") or "") != (area.get("micro_producer") or "")):
            raise ValueError("fixed and moving comparisons must share the same complete microscopic source")
        if not np.array_equal([_number(source[name]) for name in MICRO_AREAS],
                              [_number(area[name]) for name in MICRO_AREAS], equal_nan=True):
            raise ValueError("fixed and moving microscopic release-area means and intervals differ")
        method = method_name(area)
        if method in family["channels"][channel]:
            raise ValueError("multiple matched producers for one physical initial state and solver method")
        other = next(iter(family["channels"][channel].values()), None)
        if other is not None and not np.array_equal(values[:, :4], other["values"][:, :4]):
            raise ValueError("fixed and moving microscopic means, bands and time grids differ")
        family["channels"][channel][method] = {"values": values, "area": area}
    if any(set(family["channels"]) != {"node", "edge"} for family in families.values()):
        raise ValueError("matched comparisons require both node and edge energy channels")
    return {**selection, **moving_selection}, curves, areas, list(families.values()), representation, grid_selection


def _law_keys(rows):
    present = {(str(row["recommender"]), _number(row["steepness"])) for row in rows}
    return [*[key for key in KERNELS if key in present], *sorted(present - set(KERNELS))]


def _law_style(key):
    if key in KERNELS:
        index = KERNELS.index(key)
        return COLORS[index], LABELS[index]
    return ".35", f"{key[0]} ({key[1]:g})"


def _decorate(axes):
    labels = [f"{letter}{row}" for row in (1, 2) for letter in "abcd"] + ["e", "f"]
    for label, ax in zip(labels, axes):
        title = ax.get_title()
        ax.set_title("")
        ax.set_title(f"({label})" + (" " + title if title else ""), loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.14, linewidth=.4)


def _initials(areas):
    values = sorted({_number(row["initial"]) for row in areas})
    if any(not np.isfinite(value) for value in values) or len(values) > 2:
        raise ValueError("the matched manuscript layout supports at most two recorded initial states")
    # An incomplete smoke cohort keeps the absent manuscript panel visible.
    if len(values) == 1:
        values = sorted({*values, 1. if values[0] == 0 else 0.})
    return values


def _plot(areas, families, output):
    initials, laws = _initials(areas), _law_keys(areas)
    fig = plt.figure(figsize=(7.1, 4.7), layout="constrained")
    grid = fig.add_gridspec(3, 4, height_ratios=(1, 1, .95))
    top: list[Axes] = []
    columns = [(rule, initial) for rule in RULES for initial in initials]
    for row_index, channel in enumerate(("node", "edge")):
        for column, (rule, initial) in enumerate(columns):
            ax = fig.add_subplot(grid[row_index, column], sharey=top[-1] if column % 2 else None,
                                 sharex=top[column] if row_index else None)
            top.append(ax)
            selected = [family for family in families if family["source"]["dynamics"] == rule
                        and _number(family["source"]["initial"]) == initial]
            maximum = 0.
            for family in selected:
                source = family["source"]
                color, _ = _law_style((source["recommender"], _number(source["steepness"])))
                methods = family["channels"][channel]
                micro = next(iter(methods.values()))["values"]
                time = micro[:, 0]
                maximum = max(maximum, float(time[-1]))
                ax.fill_between(time, micro[:, 2], micro[:, 3], color=color, alpha=.16,
                                linewidth=0, rasterized=True)
                ax.plot(time, micro[:, 1], color=color, ls="-")
                for method in METHODS:
                    if method in methods:
                        values = methods[method]["values"]
                        ax.plot(values[:, 0], values[:, 4], color=color, ls=METHOD_STYLES[method])
            if not selected:
                ax.text(.5, .5, "No observations", transform=ax.transAxes, ha="center", va="center", color=".4")
            ax.set_xscale("symlog", linthresh=1)
            if maximum:
                ticks = sorted({0., *[value for value in (1., 10.) if value < maximum], maximum})
                ax.set(xlim=(0, maximum), xticks=ticks, xticklabels=[f"{value:g}" for value in ticks])
            if not column % 2:
                symbol = r"\rho" if channel == "node" else "E"
                ax.set_ylabel(rf"$\mathcal{{U}}_{symbol}/\mathcal{{E}}_\star$")
            else:
                ax.tick_params(axis="y", labelleft=False)
            if row_index == 0:
                ax.set_title(("HK" if rule == "hk" else "Deffuant") + f" / {initial:g}")
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel(r"Scaled time $\tau$")
    bottom = [fig.add_subplot(grid[-1, :2]), fig.add_subplot(grid[-1, 2:])]
    positions = {(rule, initial): i for i, (rule, initial) in enumerate(columns)}
    for ax, channel in zip(bottom, ("node", "edge")):
        displayed: list[float] = []
        for family in families:
            row = family["source"]
            law = (str(row["recommender"]), _number(row["steepness"]))
            color, _ = _law_style(law)
            offset = (positions[(row["dynamics"], _number(row["initial"]))] - 1.5) * .16
            x = laws.index(law) + offset
            mean, low, high = (_number(row[channel + suffix]) for suffix in ("_mean", "_lower", "_upper"))
            if np.isfinite(mean):
                if np.isfinite(low) and np.isfinite(high):
                    ax.vlines(x - .04, low, high, color=color, linewidth=.6, alpha=.7)
                marker = ("o", "s")[initials.index(_number(row["initial"]))]
                ax.plot(x - .04, mean, marker, color=color, mfc=color if row["dynamics"] == "hk" else "white", ms=4.2)
                displayed.extend(value for value in (mean, low, high) if np.isfinite(value))
            else:
                ax.text(x, .03, "n/a", transform=ax.get_xaxis_transform(), ha="center", fontsize=5.5, color=".4")
            for method, displacement, marker in (("measure", .015, "x"), ("measure_moving", .065, "+")):
                if method in family["channels"][channel]:
                    prediction = _number(family["channels"][channel][method]["area"]["pair_" + channel + "_mean"])
                    if np.isfinite(prediction):
                        ax.plot(x + displacement, prediction, marker, color=color, ms=3.5)
                        displayed.append(prediction)
                    else:
                        ax.text(x + displacement, .03, "n/a", transform=ax.get_xaxis_transform(),
                                ha="center", fontsize=5.5, color=".4")
        if displayed:
            if min(displayed) > 0:
                ax.set_yscale("log")
            else:
                ax.set_yscale("symlog", linthresh=max(1e-6, max(abs(value) for value in displayed) * 1e-4))
        symbol = r"\rho" if channel == "node" else "E"
        ax.set(title=channel.capitalize() + " relaxation time", ylabel=rf"$\widehat{{\Theta}}_{symbol}$",
               xticks=range(len(laws)), xticklabels=[_law_style(law)[1] for law in laws],
               xlim=(-.45, max(len(laws) - .55, .45)))
    _decorate([*top, *bottom])
    handles = [Line2D([], [], color=_law_style(law)[0], label=_law_style(law)[1]) for law in laws]
    handles.append(Line2D([], [], color=".3", ls="-", label="Microscopic"))
    handles.extend(Line2D([], [], color=".3", ls=METHOD_STYLES[method],
                          marker="x" if method == "measure" else "+", label=METHOD_LABELS[method])
                   for method in METHODS if any(method_name(row) == method for row in areas))
    handles.extend(Line2D([], [], color=".3", marker=marker, ls="none", label=f"Initial {initial:g}")
                   for marker, initial in zip(("o", "s"), initials))
    handles.extend(Line2D([], [], color=".3", marker="o", ls="none", mfc=fill, label=label)
                   for rule, fill, label in (("hk", ".3", "HK (filled)"), ("deffuant", "white", "Deffuant (hollow)"))
                   if any(row["dynamics"] == rule for row in areas))
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
    save(fig, output / "matched")


def render(tables, output, *, parameters=None, representation="moving_moment_v1"):
    """Render the manuscript layout without stratifying microscopic processes."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selection, curves, areas, families, representation, grid_selection = _selected(tables, parameters, representation)
    with plt.rc_context(publication_style()):
        _plot(areas, families, output)
    area_rows = [dict(row, opinion_method=method_name(row)) for row in areas]
    columns = list(dict.fromkeys(key for row in area_rows for key in row))
    write_dict_rows(output / "matched_release_areas.csv", area_rows, fields=columns)
    methods = sorted({method_name(row) for row in areas})
    sources = []
    for family in families:
        row = family["source"]
        sources.append({name: row[name] for name in (*PHYSICAL, "initial", *SOURCE_FIELDS, "micro_producer",
                                                  *SPECIFICATIONS, *MICRO_AREAS)
                        if name in row} | {"methods": sorted(family["channels"]["node"])})
    column_labels = ", ".join(("HK" if rule == "hk" else "Deffuant") + f"/initial {initial:g}"
                              for rule in RULES for initial in _initials(areas))
    result = {
        "parameters": selection, "moving_representation_version": representation, "grid_selection": grid_selection,
        "panel_layout": "manuscript_2x4_energy_and_2_areas", "peak_stratification": False,
        "quantity": "restricted_residual_energy_area", "units": "tau", "display_scale": 1.,
        "point_definition": "restricted_area_of_own_endpoint_normalized_remaining_energy",
        "bootstrap_unit": "whole_conditional_mean_energy_curve", "plateau_reference": "own_endpoint",
        "comparison_scope": "all_processes_conditional_mean", "curve_table": CURVES, "area_table": AREAS,
        "methods_present": methods,
        "methods_missing": sorted(set(METHODS) - set(methods)), "area_rows": len(areas), "curve_rows": len(curves),
        "microscopic_source_groups": sources, "microscopic_bands_shared_across_methods": True,
        "microscopic_areas_shared_across_methods": True,
        "figures": ["matched"], "area_data_table": "matched_release_areas.csv",
        "files": ["matched.pdf", "matched.png", "matched_release_areas.csv", "matched.txt", "matched_plot_manifest.json"],
        "caption": "Matched microscopic dynamics and deterministic measure map predictions at the selected physical parameters. "
                   "Panels a1-d1 and a2-d2 show node and edge energies, respectively; columns are " + column_labels + ". "
                   "Each solid microscopic curve is the "
                   "mean of all recorded processes conditional on its initial state, with a pointwise process-bootstrap "
                   "band. Fixed-grid and moving-support predictions share this verified microscopic source and are shown with "
                   "dashed and dash-dot lines. No processes are separated by terminal peak count. Panels e/f show "
                   "the node/edge finite-window integrated energy-relaxation times in scaled-time units tau, "
                   "using each curve's own endpoint plateau and release amplitude, retaining signed residual "
                   "contributions. Microscopic points and process-"
                   "bootstrap intervals are drawn once per conditional cohort; each bootstrap forms its complete "
                   "mean curve and re-estimates that curve's endpoint plateau before integrating. These are "
                   "relaxation-time diagnostics, not prediction-error measures or unconditional population uncertainty. "
                   "Circle/square microscopic markers denote initial state and filled/hollow markers denote "
                   "HK/Deffuant; x/+ markers denote fixed-grid/moving-support predicted relaxation times without bootstrap "
                   "intervals. Complete process counts, initial hashes, process seeds, producer identities, "
                   "microscopic relaxation-time estimates and bootstrap bounds, and deterministic times are retained in "
                   "matched_release_areas.csv with no percent conversion. "
                   "Raw-energy predictions are displayed on the microscopic recorded time grid by linear "
                   "interpolation and last-value hold. The existing conditional relaxation-time analysis uses this "
                   "same microscopic time grid for deterministic predictions. Such a held tail is a specified "
                   "approximation, not an observed continuation. The own-endpoint finite-window relaxation time does not "
                   "establish an infinite-time plateau. An undefined relaxation time is marked n/a; a single-process estimate "
                   "has no bootstrap interval.",
    }
    (output / "matched.txt").write_text(result["caption"] + "\n", encoding="utf-8")
    (output / "matched_plot_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
