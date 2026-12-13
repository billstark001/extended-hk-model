"""Terminal peak comparisons on declared physical supports and process units."""

import json
from collections import defaultdict

import numpy as np

from common.io.json import fingerprint
from common.io.records import content_fingerprint
from common.statistics import bootstrap_weights
from theory.energy_statistics import conditional_energy_gap_statistics
from theory.release import release_clock
from theory.release.ensemble import clock_statistics

from .solver_observations import DISPLAY_KDE, cell_display_peaks, display_peaks

TERMINAL_PEAK_PROTOCOL = {
    **DISPLAY_KDE,
    "primary_relative_prominence": .02,
    "microscopic_support": "continuous microscopic_opinions when recorded; otherwise the declared recorded cell distribution",
    "cell_law": "piecewise-uniform cell masses convolved analytically with the Gaussian kernel",
    "comparison": "equal terminal peak counts, before conditional-process averaging",
    "consensus_event": False,
}


def _missing(basis="not_recorded"):
    return {
        "terminal_peak_count": "", "terminal_peak_positions": "",
        "terminal_peak_status": "not_recorded", "terminal_peak_basis": basis,
        "terminal_peak_sensitivity_consistent": "", "terminal_peak_grid_bins": "",
        "terminal_peak_count_01pct": "", "terminal_peak_count_05pct": "",
    }


def _peaks(positions, masses, basis):
    x, m = np.asarray(positions, dtype=float), np.asarray(masses, dtype=float)
    if x.ndim != 1 or m.shape != x.shape or not len(x):
        raise ValueError("terminal peak support and mass shapes disagree")
    if (not np.isfinite(x).all() or not np.isfinite(m).all() or np.any(m < 0) or m.sum() <= 0
            or np.any(np.abs(x) > 1 + 1e-10)):
        raise ValueError("terminal peaks require a finite positive measure")
    values = display_peaks(x, m / m.sum())
    return _peak_metadata(values, basis)


def _peak_metadata(values, basis, bins=""):
    return {
        "terminal_peak_count": values["display_peak_count_02pct"],
        "terminal_peak_positions": values["display_peak_positions_02pct"],
        "terminal_peak_status": "recorded", "terminal_peak_basis": basis,
        "terminal_peak_sensitivity_consistent": values["display_peak_sensitivity_consistent"],
        "terminal_peak_grid_bins": bins,
        "terminal_peak_count_01pct": values["display_peak_count_01pct"],
        "terminal_peak_count_05pct": values["display_peak_count_05pct"],
    }


def _cell_peaks(masses, bins):
    return _peak_metadata(cell_display_peaks(masses, bins), "recorded_cell_distribution", bins)


def case_terminal_peaks(case):
    """Read actual moving atoms or the fixed method's declared cell law."""
    if "terminal_peak_status" in case:
        return {name: value for name, value in case.items() if name.startswith("terminal_peak_")}
    if case.get("opinion_method", "measure") == "measure_moving":
        if not all(name in case for name in ("final_native_positions", "final_native_masses")):
            return _missing()
        return _peaks(case["final_native_positions"], case["final_native_masses"], "native_support")
    if "final_rho" not in case:
        return _missing()
    return _cell_peaks(case["final_rho"], case["bins"])


def frame_terminal_peaks(frame, parameters, *, microscopic=False):
    """Retain the microscopic observation's native or declared cell-law basis."""
    if microscopic:
        opinions = np.asarray(frame.get("microscopic_opinions", []), dtype=float)
        if opinions.size:
            if opinions.ndim != 1 or len(opinions) != parameters["population"]:
                raise ValueError("microscopic terminal opinions disagree with population")
            return _peaks(opinions, np.ones(len(opinions)), "microscopic_opinions")
        if np.asarray(frame.get("rho", [])).size:
            return _cell_peaks(frame["rho"], parameters["bins"])
        return _missing("terminal_distribution_not_recorded")
    positions = np.asarray(frame.get("positions", []), dtype=float)
    if positions.size:
        return _peaks(positions, frame["rho"], "native_support")
    if parameters.get("opinion_method", "measure") == "measure_moving":
        return _missing()
    masses = np.asarray(frame.get("rho", []), dtype=float)
    if not masses.size:
        return _missing()
    return _cell_peaks(masses, parameters["bins"])


def peak_comparison(current, reference):
    """Keep terminal branch agreement distinct from a raw trajectory error."""
    comparable = current["terminal_peak_status"] == reference["terminal_peak_status"] == "recorded"
    relation = ("same_peaks" if current["terminal_peak_count"] == reference["terminal_peak_count"] else "different_peaks") \
        if comparable else "unknown"
    return {**current, **{"reference_" + name: value for name, value in reference.items()}, "peak_agreement": relation}


def matched_peak_bands(records, protocol, tables, *, peak_cache=None):
    """Recompute conditional curves and trajectory gaps after process grouping.

    No peak count is assigned to a conditional mean mixture. A process belongs
    to the same/different category relative to its deterministic prediction;
    historical cell distributions retain their explicit observation basis.
    """
    groups = defaultdict(list)
    cache = peak_cache if peak_cache is not None else {}
    for record in records:
        task, result = record["task"], record["result"]
        if "matched" not in task["roles"] or "pair" not in result:
            continue
        parameters = task["parameters"]
        source_id = task.get("source_task_id", task["id"])
        if source_id not in cache:
            micro_parameters = record.get("micro_task", task)["parameters"]
            cache[source_id] = frame_terminal_peaks(result["frames"][-1], micro_parameters, microscopic=True)
        micro = cache[source_id]
        prediction = frame_terminal_peaks(result["pair"]["frames"][-1], parameters)
        relation = peak_comparison(micro, prediction)["peak_agreement"]
        identity = fingerprint({"parameters": parameters, "cohort": task.get("analysis_cohort", ""),
                                "initial_hash": result["initial_hash"]})
        groups[identity].append((record, relation, micro, prediction))
    for entries in groups.values():
        total = len(entries)
        if len({content_fingerprint(entry[0]["result"]["pair"]["frames"]) for entry in entries}) != 1:
            raise ValueError("deterministic prediction changed across terminal peak process groups")
        for relation in ("same_peaks", "different_peaks", "unknown"):
            selected = sorted((entry for entry in entries if entry[1] == relation),
                              key=lambda entry: entry[0]["task"]["process_seed"])
            if not selected:
                continue
            first = selected[0][0]
            task, result = first["task"], first["result"]
            parameters = task["parameters"]
            time = np.asarray([frame["time"] for frame in result["frames"]]) * parameters["alpha"]
            pair_time = np.asarray([frame["time"] for frame in result["pair"]["frames"]]) * parameters["alpha"]
            if not len(time) or not len(pair_time) or time[0] != pair_time[0]:
                raise ValueError("terminal peak comparisons require the same initial observation time")
            if len({entry[0]["task"]["process_seed"] for entry in selected}) != len(selected):
                raise ValueError("duplicate processes in terminal peak category")
            if any(not np.array_equal(time, np.asarray([frame["time"] for frame in entry[0]["result"]["frames"]])
                                      * parameters["alpha"]) for entry in selected):
                raise ValueError("terminal peak category time grids differ")
            counts = sorted({entry[2]["terminal_peak_count"] for entry in selected if entry[2]["terminal_peak_status"] == "recorded"})
            bases = sorted({entry[2]["terminal_peak_basis"] for entry in selected})
            grid_bins = sorted({entry[2]["terminal_peak_grid_bins"] for entry in selected
                                if entry[2]["terminal_peak_grid_bins"] != ""})
            micro_bins = sorted({entry[0].get("micro_task", entry[0]["task"])["parameters"]["bins"] for entry in selected})
            md = {
                **parameters, "opinion_method": parameters.get("opinion_method", "measure"),
                **{name: parameters.get(name, "") for name in ("moving_representation_version", "moving_supports_per_bin",
                                                                "moving_hk_closure", "moving_structure_mode")},
                "initial": task["initial"], "initial_hash": result["initial_hash"],
                "producer_cohort": task.get("analysis_cohort", ""),
                "micro_producer": task.get("micro_producer", ""), "pair_producer": task.get("pair_producer", ""),
                "peak_agreement": relation, "micro_terminal_peak_count": counts[0] if len(counts) == 1 else "",
                "micro_terminal_peak_counts": json.dumps(counts),
                "pair_terminal_peak_count": selected[0][3]["terminal_peak_count"],
                "micro_terminal_peak_basis": bases[0] if len(bases) == 1 else "mixed_recorded_supports",
                "micro_terminal_peak_bases": json.dumps(bases),
                "pair_terminal_peak_basis": selected[0][3]["terminal_peak_basis"],
                "micro_terminal_peak_sensitivity_consistent": all(entry[2]["terminal_peak_sensitivity_consistent"]
                                                                   for entry in selected),
                "pair_terminal_peak_sensitivity_consistent": selected[0][3]["terminal_peak_sensitivity_consistent"],
                "micro_terminal_peak_grid_bins": grid_bins[0] if len(grid_bins) == 1 else "",
                "pair_terminal_peak_grid_bins": selected[0][3]["terminal_peak_grid_bins"],
                "micro_bins": micro_bins[0] if len(micro_bins) == 1 else "",
                "micro_observation_bins": json.dumps(micro_bins),
                "pair_bins": parameters["bins"],
                "comparison_grid_compatible": all(bins == parameters["bins"] for bins in micro_bins),
                "processes": len(selected), "peak_group_processes": len(selected), "total_processes": total,
                "process_seeds": ",".join(str(entry[0]["task"]["process_seed"]) for entry in selected),
                "uncertainty": "conditional process bootstrap within terminal peak agreement category",
            }
            matrices = {name: np.asarray([[frame["exact_" + name + "_energy"] for frame in entry[0]["result"]["frames"]]
                                          for entry in selected]) for name in ("node", "edge")}
            recorded_predictions = {name: np.asarray([frame[name + "_energy"] for frame in result["pair"]["frames"]])
                                    for name in ("node", "edge")}
            predictions = {name: np.interp(time, pair_time, values) for name, values in recorded_predictions.items()}
            weights = bootstrap_weights(len(selected), protocol)
            quantile = (1 - protocol["confidence_level"]) / 2
            for name, values in matrices.items():
                low, high = np.quantile(weights @ values, [quantile, 1 - quantile], axis=0)
                for i, at in enumerate(time):
                    tables.add("matched_curves_by_peaks", {
                        **md, "channel": name, "tau": float(at), "mean": float(values[:, i].mean()),
                        "lower": float(low[i]) if len(selected) > 1 else "",
                        "upper": float(high[i]) if len(selected) > 1 else "", "pair": float(predictions[name][i]),
                        "confidence_level": protocol["confidence_level"],
                    })
            gap_row = {
                **md,
                "metric": "relative_mean_absolute_gap",
                "calculation_scale": 1,
                "comparison_scope": "terminal_peak_subset_conditional_mean",
                "reference": "conditional_microscopic_mean",
                "estimate": "conditional_mean_energy_trajectory_gap",
                "time_units": "tau=alpha*t",
                "confidence_level": protocol["confidence_level"],
                "bootstrap_samples": len(weights),
            }
            for name, values in matrices.items():
                gap, _ = conditional_energy_gap_statistics(
                    time, values, pair_time, recorded_predictions[name], weights,
                    confidence=protocol["confidence_level"], window_policy="pair_max_last_value",
                )
                gap_row.update({
                    name + "_gap": gap["relative_mean_absolute_gap"],
                    name + "_lower": gap["lower"],
                    name + "_upper": gap["upper"],
                    name + "_valid_fraction": gap["valid_fraction"],
                    name + "_bootstrap_valid_samples": gap["bootstrap_valid_samples"],
                    name + "_reference_initial_energy": gap["reference_initial_energy"],
                    name + "_integrated_absolute_gap": gap["integrated_absolute_gap"],
                    name + "_normalization_status": gap["normalization_status"],
                })
                gap_row.update({key: gap[key] for key in (
                    "window_policy", "comparison_horizon_tau", "reference_observed_horizon_tau",
                    "observed_horizon_tau", "reference_held_duration_tau", "held_duration_tau",
                    "coverage_status", "observed_coverage_status",
                )})
            tables.add("matched_energy_gaps_by_peaks", gap_row)
            pair_clocks = {name: release_clock(pair_time, values) for name, values in recorded_predictions.items()}
            for plateaus in (None, {name: clock.plateau for name, clock in pair_clocks.items()}):
                stat, _ = clock_statistics(time, matrices["node"], matrices["edge"], weights,
                                           confidence=protocol["confidence_level"], plateaus=plateaus)
                row = {**md, **stat, "time_units": "tau=alpha*t", "release_clock_diagnostic": True,
                       "release_clock_reference": "conditional microscopic mean release area"}
                for name, clock in pair_clocks.items():
                    row["pair_" + name + "_mean"] = clock.area
                    row[name + "_release_clock_relative_change"] = abs(clock.area / stat[name + "_mean"] - 1) if stat[name + "_mean"] > 0 else np.nan
                row["pair_edge_to_node"] = pair_clocks["edge"].area / pair_clocks["node"].area if pair_clocks["node"].area > 0 else np.nan
                tables.add("conditional_means_by_peaks", row)
