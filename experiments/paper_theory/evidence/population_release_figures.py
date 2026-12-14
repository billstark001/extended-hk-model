"""Formal microscopic population structure and processwise release-area layout.

This renderer consumes already-computed process/group statistics. It validates
the complete three-law, five-population design and the one-initial-group SEM;
it neither reruns trajectories nor recalculates release clocks.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

from common.io.json import atomic_json, sha
from common.plotting.figures import save

from .figure_style import publication_style
from .population_micro import KERNEL_INDICES
from .population_release import GROUP_TABLE, PROCESS_TABLE, SUMMARY_TABLE
from .protocol import KERNELS

POPULATIONS = (250, 500, 1000, 2000, 4000)
RECOMMENDERS = ("random", "opinion_random", "structure_random_l0")
FORMAL_KERNELS = dict(KERNELS[index] for index in KERNEL_INDICES)
RULES = ("hk", "deffuant")
METRICS = ("opinion_variance", "excess_concordance", "theta_node", "theta_edge", "delta")
AREA_METRICS = METRICS[2:]
MARKER_SIZE = 1.55
LEFT_SERIES = tuple((rule, rec) for rec in RECOMMENDERS for rule in RULES)
LEFT_LOG2_OFFSETS = dict(zip(LEFT_SERIES, np.linspace(-.075, .075, len(LEFT_SERIES))))
RIGHT_LOG2_OFFSETS = dict(zip(RECOMMENDERS, (-.05, 0., .05)))
COLORS = {"random": "#555555", "opinion_random": "#166da8", "structure_random_l0": "#bd4e19"}
LABELS = {"random": "Random", "opinion_random": "Opinion4", "structure_random_l0": "Structure4"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _identity(row: dict[str, Any]) -> tuple[str, str, str, int]:
    return str(row["metric"]), str(row.get("rule", row.get("dynamics"))), str(row["recommender"]), int(row["population"])


def validate_inputs(summary: list[dict[str, Any]], groups: list[dict[str, Any]]) -> tuple[dict, dict]:
    """Reconcile each plotted mean/SEM with all four initial groups."""
    expected = {(m, rule, rec, n) for m in METRICS for rule in RULES for rec in RECOMMENDERS for n in POPULATIONS}
    data = {_identity(row): row for row in summary}
    if len(summary) != len(expected) or set(data) != expected:
        raise ValueError("formal population figure requires all 150 unique metric/condition means")
    if len(groups) != 4 * len(expected):
        raise ValueError("formal population figure requires all 600 initial-state metric means")
    grouped: dict[tuple, list] = {key: [] for key in expected}
    for row in groups:
        key = _identity(row)
        if key not in grouped:
            raise ValueError("group row is outside the complete scientific design")
        grouped[key].append(row)
    max_mean_error = max_sem_error = 0.0
    for key, row in data.items():
        counts = tuple(int(row[name]) for name in ("n_initial", "processes_per_initial", "n_process"))
        if counts != (4, 4, 16):
            raise ValueError("every condition must retain four initial states and four processes per state")
        selected = grouped[key]
        if len(selected) != 4 or sorted(int(g.get("initial", g.get("group_index"))) for g in selected) != list(range(4)):
            raise ValueError("initial-state groups must be unique and complete 0..3")
        values = np.asarray([float(g["value"]) for g in selected])
        mean, sem = float(row["mean"]), float(row["se"])
        if not np.isfinite([*values, mean, sem]).all() or sem < 0:
            raise ValueError("initial means and summary mean/SEM must be finite")
        actual_mean, actual_sem = float(values.mean()), float(values.std(ddof=1) / 2)
        if not np.isclose(mean, actual_mean, rtol=1e-11, atol=1e-13) or not np.isclose(sem, actual_sem, rtol=1e-11, atol=1e-13):
            raise ValueError("mean/SEM does not equal the four independent initial-state summaries")
        max_mean_error = max(max_mean_error, abs(mean - actual_mean))
        max_sem_error = max(max_sem_error, abs(sem - actual_sem))
    return data, {"summary_rows": len(summary), "initial_metric_means": len(groups),
                  "mean_vs_groups_max_abs_error": max_mean_error, "SEM_vs_groups_max_abs_error": max_sem_error,
                  "SEM_definition": "sample standard deviation of four initial-state means / sqrt(4), ddof=1"}


def _limits(rows, *, include_zero=False, nonnegative=False):
    low = min(float(row["mean"]) - float(row["se"]) for row in rows)
    high = max(float(row["mean"]) + float(row["se"]) for row in rows)
    if include_zero:
        low, high = min(low, 0), max(high, 0)
    margin = .075 * max(high - low, 1e-6 * max(abs(low), abs(high), 1))
    return max(0, low - margin) if nonnegative else low - margin, high + margin


def _draw_series(axis, data, metric, rule, rec, records):
    color = COLORS[rec]
    marker, style = ("o", "-") if rule == "hk" else ("s", "--")
    rows = [data[(metric, rule, rec, n)] for n in POPULATIONS]
    offset = LEFT_LOG2_OFFSETS[(rule, rec)] if metric in METRICS[:2] else RIGHT_LOG2_OFFSETS[rec]
    displayed = np.asarray(POPULATIONS) * 2. ** offset
    axis.plot(displayed, [float(row["mean"]) for row in rows], color=color, ls=style, lw=.85, zorder=2)
    for n, x, row in zip(POPULATIONS, displayed, rows):
        mean, sem = float(row["mean"]), float(row["se"])
        bars = axis.errorbar([x], [mean], yerr=[sem], fmt="none", ecolor=color, elinewidth=.65,
                             capsize=1.6, capthick=.6, zorder=3)
        point, = axis.plot([x], [mean], marker=marker, linestyle="none", color=color, markerfacecolor=color,
                           markersize=MARKER_SIZE, markeredgewidth=.65, zorder=4)
        identity = f"{metric}:{rule}:{rec}:N{n}"
        point.set_gid(identity + ":mean")
        bars.lines[2][0].set_gid(identity + ":SEM")
        records.append({"identity": identity, "metric": metric, "rule": rule, "recommender": rec, "population": n,
                        "display_population": float(x), "display_log2_offset": float(offset),
                        "mean": mean, "se": sem, "solid": True, "marker_size_pt": MARKER_SIZE,
                        "point": point, "errorbar": bars, "marker": marker, "face": color})


def _validate_artists(records):
    if len(records) != 150:
        raise ValueError("formal figure must contain all 150 mean/SEM points")
    clean, maximum = [], 0.0
    for record in records:
        point, bars = record["point"], record["errorbar"]
        actual = np.asarray([point.get_xdata()[0], point.get_ydata()[0]], dtype=float)
        expected = np.asarray([record["display_population"], record["mean"]])
        segment = np.asarray(bars.lines[2][0].get_segments()[0])
        expected_segment = np.asarray([[record["display_population"], record["mean"] - record["se"]],
                                       [record["display_population"], record["mean"] + record["se"]]])
        error = max(float(np.max(abs(actual - expected))), float(np.max(abs(segment - expected_segment))))
        if (error > 1e-13 or point.get_marker() != record["marker"]
                or point.get_markersize() != MARKER_SIZE
                or not np.allclose(to_rgba(point.get_markerfacecolor()), to_rgba(record["face"]))
                or not np.isclose(record["display_population"], record["population"] * 2. ** record["display_log2_offset"])):
            raise ValueError("plotted coordinates, SEM, solid marker or display offset differ from the summary")
        lower, upper = point.axes.get_ylim()
        if record["mean"] - record["se"] < lower - 1e-13 or record["mean"] + record["se"] > upper + 1e-13:
            raise ValueError("an initial-state SEM endpoint is clipped")
        maximum = max(maximum, error)
        clean.append({key: value for key, value in record.items() if key not in ("point", "errorbar", "face")})
    return {"verified_mean_SEM_artists": len(records), "verified_solid_markers": len(records),
            "max_abs_artist_coordinate_error": maximum, "SEM_endpoints_clipped": 0, "points": clean}


def caption(protocol):
    epsilon, ratio = protocol.get("epsilon", .4), protocol.get("ratio", 2)
    maximum = protocol.get("maximum_tau", 400)
    bins = protocol.get("bins", 161)
    return (
        f"Microscopic structure and energy response across N=250,500,1000,2000,4000 at epsilon={epsilon:g} and r={ratio:g}. "
        "(a,e) Continuous opinion variance and excess concordance at each process's actual terminal state. "
        f"Excess concordance uses the B{bins} joint-edge observation and its actual source/target marginals. "
        "The remaining columns show node and edge finite-window integrated energy-relaxation times and the mean processwise log edge-to-node relaxation-time ratio, "
        "with HK in (b-d) and Deffuant in (f-h). Each process uses its own observed energy window and guarded tail-median reference, "
        f"ending at the EHK natural stop or the physical cap tau={maximum:g}; terminal times may differ. "
        "Every functional, including the log ratio, is calculated per process, averaged over four processes within an initial state, "
        "then over four independent initial states equally. Bars give one SEM across the four initial-state means "
        "(sample standard deviation / sqrt(4)). Gray/blue/brown distinguish Random/Opinion4/Structure4; "
        "solid lines with circles denote HK and dashed lines with squares Deffuant. Small horizontal offsets separate overlapping bars; "
        "ticks retain the nominal population sizes. All 480 processes are retained. Right-side column scales are shared between the two rules."
    )


def render(summary, groups, output, *, protocol):
    """Write audited PDF/PNG/caption from complete processwise summaries."""
    if protocol.get("window_policy") != "own_observed" or protocol.get("structure_observation") != "own_terminal":
        raise ValueError("formal population renderer requires own observed windows and own terminal structure")
    data, source_validation = validate_inputs(summary, groups)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({**publication_style(), "pdf.compression": 9}):
        fig, axes = plt.subplots(2, 4, figsize=(8.8, 3.7), sharex=True)
        for column in (1, 2, 3):
            axes[1, column].sharey(axes[0, column])
        records: list[dict[str, Any]] = []
        for row, metric in enumerate(METRICS[:2]):
            for rule in RULES:
                for rec in RECOMMENDERS:
                    _draw_series(axes[row, 0], data, metric, rule, rec, records)
            axes[row, 0].set_ylim(*_limits([value for key, value in data.items() if key[0] == metric],
                                           include_zero=True, nonnegative=metric == "opinion_variance"))
            if row == 1:
                axes[row, 0].axhline(0, color=".65", ls=":", lw=.6, zorder=0)
        right_limits = {}
        for column, metric in enumerate(AREA_METRICS, start=1):
            for row, rule in enumerate(RULES):
                for rec in RECOMMENDERS:
                    _draw_series(axes[row, column], data, metric, rule, rec, records)
            limits = _limits([value for key, value in data.items() if key[0] == metric], include_zero=metric == "delta")
            axes[0, column].set_ylim(*limits)
            right_limits[metric] = list(limits)
            if metric == "delta":
                for row in range(2):
                    axes[row, column].axhline(0, color=".65", ls=":", lw=.6, zorder=0)
        titles = ("Opinion variance", "HK / Node relaxation time", "HK / Edge relaxation time", "HK / Log time ratio",
                  "Excess concordance", "Deffuant / Node relaxation time", "Deffuant / Edge relaxation time", "Deffuant / Log time ratio")
        for index, axis in enumerate(axes.flat):
            axis.set_xscale("log", base=2)
            axis.set_xticks(POPULATIONS)
            axis.set_xlim(POPULATIONS[0] / 1.13, POPULATIONS[-1] * 1.13)
            axis.xaxis.set_major_formatter(FuncFormatter(lambda n, _: str(int(n))))
            axis.xaxis.set_minor_formatter(NullFormatter())
            axis.set_title(f"({chr(97 + index)}) {titles[index]}", loc="left", pad=3)
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(alpha=.12, linewidth=.35)
            axis.set_axisbelow(True)
            if index >= 4:
                axis.set_xlabel(r"Population $N$", labelpad=2)
        axes[0, 0].set_ylabel("Variance", labelpad=2)
        axes[1, 0].set_ylabel("Excess concordance", labelpad=2)
        for row in range(2):
            axes[row, 1].set_ylabel(r"$\widehat{\Theta}_\rho$", labelpad=2)
            axes[row, 2].set_ylabel(r"$\widehat{\Theta}_E$", labelpad=2)
            axes[row, 3].set_ylabel("Mean log ratio", labelpad=2)
        handles = [Line2D([], [], color=COLORS[rec], lw=.85, label=LABELS[rec]) for rec in RECOMMENDERS]
        handles += [Line2D([], [], color=".3", ls=style, marker=shape, markersize=MARKER_SIZE, label=label)
                    for shape, style, label in (("o", "-", "HK"), ("s", "--", "Deffuant"))]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .12), ncol=5, frameon=False,
                   columnspacing=1.1, handlelength=1.7, handletextpad=.5)
        fig.tight_layout(rect=(.002, .16, .998, .995), h_pad=.65, w_pad=.65)
        validation = _validate_artists(records)
        layout = {"shape": [2, 4], "nominal_inches": [8.8, 3.7], "no_suptitle_or_subtitle": True,
                  "right_axis_limits_shared_across_HK_Deffuant": right_limits,
                  "left_axis_limits": {METRICS[row]: list(axes[row, 0].get_ylim()) for row in range(2)},
                  "display_offsets": {"units": "log2(N)", "nominal_population_ticks": list(POPULATIONS),
                                      "left_six_series": {f"{rule}:{rec}": float(value)
                                                          for (rule, rec), value in LEFT_LOG2_OFFSETS.items()},
                                      "right_three_series": RIGHT_LOG2_OFFSETS},
                  "marker_size_pt": MARKER_SIZE, "all_markers_solid": True,
                  "mesoscopic_series": 0, "initial_group_clouds": 0, "artist_validation": validation}
        save(fig, output / "population")
        plt.close(fig)
    text = caption(protocol)
    (output / "population.txt").write_text(text + "\n", encoding="utf-8")
    files = ["population" + suffix for suffix in (".pdf", ".png", ".txt")]
    if (output / "population.pdf").stat().st_size >= 1 << 20:
        raise ValueError("formal population PDF exceeds 1 MiB")
    result = {"schema": 1, "layout": layout, "source_summary_validation": source_validation,
              "protocol": protocol, "caption": text, "files": files,
              "all_processes_retained": True, "processes": 480,
              "renderer_sources": {Path(inspect.getfile(f)).name: sha(Path(inspect.getfile(f)))
                                   for f in (render, publication_style, save)},
              "output_sha256": {name: sha(output / name) for name in files}}
    atomic_json(output / "plot_manifest.json", result)
    return result


def render_tables(tables, output, *, parameters=None):
    """Select a complete authenticated cohort through the public plot entry."""
    requested = dict(parameters or {})
    epsilons = {float(row["epsilon"]) for row in tables[SUMMARY_TABLE]}
    requested.setdefault("epsilon", .4 if .4 in epsilons else next(iter(epsilons), .4))
    selected = {name: [row for row in rows if all(row.get(key) == value for key, value in requested.items())]
                for name, rows in tables.items()}
    processes = selected[PROCESS_TABLE]
    if not processes:
        raise ValueError("population_release has no complete natural-stop cohort at the selected parameters")
    fixed = ("epsilon", "ratio", "alpha", "degree", "recommendations", "bins", "dt", "horizon",
             "quadrature", "opinion_tolerance", "record_tau", "producer_cohort", "initial_specification",
             "request_specification", "micro_producer", "pair_producer")
    ambiguous = [name for name in fixed if len({row.get(name) for row in processes}) > 1]
    if ambiguous:
        raise ValueError("population_release mixes scientific settings or producer cohorts; select " + ", ".join(ambiguous))
    if any(row.get("window_policy") != "own_observed" or row.get("structure_observation") != "own_terminal"
           for rows in selected.values() for row in rows):
        raise ValueError("population_release requires authenticated own observed windows and own terminal structure")
    if any(row.get("recommender") not in FORMAL_KERNELS
           or row.get("steepness") != FORMAL_KERNELS[row["recommender"]]
           for rows in selected.values() for row in rows):
        raise ValueError("population_release requires the declared Random, Opinion4 and Structure4 recommendation exponents in every analysis table")
    identities = {(row["rule"], row["recommender"], int(row["population"]),
                   int(row["initial"]), int(row["branch"])) for row in processes}
    expected = {(rule, rec, n, g, b) for rule in RULES for rec in RECOMMENDERS for n in POPULATIONS
                for g in range(4) for b in range(4)}
    if len(processes) != 480 or identities != expected or len({row["process_id"] for row in processes}) != 480:
        raise ValueError("population_release requires the complete three-law/five-N, four-initial/four-process cohort")
    hashes: dict[tuple[int, int], set[str]] = {}
    for row in processes:
        hashes.setdefault((int(row["population"]), int(row["initial"])), set()).add(row["initial_hash"])
    if any(len(values) != 1 for values in hashes.values()) or len({next(iter(values)) for values in hashes.values()}) != 20:
        raise ValueError("population_release requires 20 physical initial states shared across rules and recommendation laws")
    first = processes[0]
    if len({row["maximum_tau"] for row in processes}) != 1:
        raise ValueError("population_release mixes physical observation caps")
    protocol = {name: first[name] for name in fixed if name in first}
    protocol.update(window_policy="own_observed", structure_observation="own_terminal",
                    maximum_tau=first["maximum_tau"], process_count=len(processes),
                    initial_state_groups=120, unique_physical_initial_states=20,
                    minimum_observed_tau=min(row["observation_tau"] for row in processes),
                    maximum_observed_tau=max(row["observation_tau"] for row in processes),
                    population_values=list(POPULATIONS), all_processes_retained=True,
                    grouping="per-process observable -> four-process initial mean -> four equally weighted initial means",
                    uncertainty="one SEM: sample standard deviation of four initial-state means / sqrt(4), ddof=1",
                    release_function="theory.release.release_clock(tau, energy)",
                    release_reference="own guarded sample-tail median; no clipping and no extrapolation")
    result = render(selected[SUMMARY_TABLE], selected[GROUP_TABLE], output, protocol=protocol)
    result.update(parameters=requested, analysis_tables=[PROCESS_TABLE, GROUP_TABLE, SUMMARY_TABLE])
    atomic_json(Path(output) / "plot_manifest.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    result = render(read_rows(args.summary), read_rows(args.groups), args.output_dir, protocol=protocol)
    result["inputs"] = {str(path.resolve()): sha(path) for path in (args.summary, args.groups, args.protocol)}
    atomic_json(args.output_dir / "plot_manifest.json", result)
    return result


if __name__ == "__main__":
    main()
