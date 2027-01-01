"""Offline assembly from this design's frozen records, without historical inputs."""

import inspect
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, cast

import numpy as np

from common.experiments.artifacts import ArtifactStage, DBArtifactCache
from common.experiments.lifecycle import session_lock
from common.experiments.plans import coverage as task_coverage
from common.io.json import atomic_json, fingerprint, sha
from common.io.records import content_fingerprint
from common.statistics import bootstrap_weights, clustered_interval, hierarchical_weights, paired_difference
from common.storage.documents import DocumentStore
from theory.energy_statistics import conditional_energy_gap_statistics
from theory.release import release_clock
from theory.release.ensemble import clock_statistics, plateau_check
from theory.runtime.completed import micro_endpoint
from theory.scaling import curve_distance, energy_curve_comparison, residual_area_comparison
from theory.types import MicroFrame, PairFrame, ResolvedMicroRecord
from theory.validation import compare_fields

from ..scaling.analyze import scaling_rows
from ..types import EvidenceReport
from . import solver_observations
from .bundle import Bundle, export_raw
from .observations import (
    Tables,
    actual_fields,
    comparison_fields,
    independent_observations,
    matched_bands,
    micro_population_observations,
    micro_variation_components,
    population_variation,
    representative_fields,
)
from .peak_observations import (
    TERMINAL_PEAK_PROTOCOL,
    case_terminal_peaks,
    frame_terminal_peaks,
    matched_peak_bands,
    peak_comparison,
)
from .population_release import analysis_tables as population_release_tables
from .population_release import excess_concordance, process_observation, summaries, tail_count
from .solver_observations import METHOD_KEYS, method_identity
from .storage import DATABASE

KEYS = (
    "dynamics",
    "recommender",
    "steepness",
    "epsilon",
    "ratio",
    "alpha",
    "population",
    "bins",
    "quadrature",
    "dt",
    "horizon",
    "degree",
    "recommendations",
    "opinion_tolerance",
    "record_tau",
)
def key(p, exclude=()):
    return (*tuple(p[k] for k in KEYS if k not in exclude), *(method_identity(p) if "opinion_method" not in exclude else ()))


def metadata(p):
    return {
        **{k: p[k] for k in (*KEYS, *METHOD_KEYS, "initial_specification", "request_specification",
                             "producer_cohort", "micro_producer", "pair_producer") if k in p},
        **{k: v for k, v in p.items() if k.startswith("terminal_peak_")},
    }


def task_metadata(task):
    return {
        **metadata(task["parameters"]),
        **({"producer_cohort": task["analysis_cohort"], "micro_producer": task.get("micro_producer", ""),
            "pair_producer": task.get("pair_producer", "")} if "analysis_cohort" in task else {}),
    }


def retain_projection(frame: MicroFrame | PairFrame, endpoint: bool) -> bool:
    """Keep state fields at declared snapshots or the observed endpoint."""
    if np.asarray(frame.get("edge", [])).size or endpoint:
        if "rho" in frame:
            frame["rho"] = np.asarray(frame["rho"], dtype=float)
        if "edge" in frame:
            frame["edge"] = np.asarray(frame["edge"], dtype=float)
        return True
    return False


def compact_record(record: ResolvedMicroRecord) -> ResolvedMicroRecord:
    """Keep full fields only at snapshots/endpoints, not at every energy sample."""
    result = record["result"]
    if "pair_frames_fingerprint" not in result:
        result["pair_frames_fingerprint"] = content_fingerprint(result["pair"]["frames"])
    micro = result["frames"]
    for i, frame in enumerate(micro):
        if not retain_projection(frame, i == len(micro) - 1):
            micro[i] = {
                "time": frame["time"],
                "step": frame["step"],
                "exact_node_energy": frame["exact_node_energy"],
                "exact_edge_energy": frame["exact_edge_energy"],
            }
    pair = result["pair"]["frames"]
    for i, prediction in enumerate(pair):
        if not retain_projection(prediction, i == len(pair) - 1):
            pair[i] = {
                "time": prediction["time"],
                "step": prediction["step"],
                "node_energy": prediction["node_energy"],
                "edge_energy": prediction["edge_energy"],
            }
    return record


def pairing_excess(frame, epsilon, bins=None):
    """Binned concordance relative to independent pairing at actual marginals."""
    if bins is None:
        bins = len(frame.get("projected_rho", frame["rho"]))
    centers, _, edge = actual_fields(frame, bins)
    edge = edge / edge.sum()
    concordance = np.abs(centers[:, None] - centers[None, :]) <= epsilon
    reference = np.outer(edge.sum(1), edge.sum(0))
    return float(np.sum((edge - reference) * concordance))


def check(time, values, protocol):
    return plateau_check(
        time,
        values,
        window=protocol["plateau_window_tau"],
        minimum_horizon=protocol["minimum_plateau_tau"],
        tolerance=protocol["plateau_relative_tolerance"],
    )


def clock_rows(time, energies, protocol, md):
    """Use the same long endpoint reference at every prefix, retaining tail sensitivity."""
    rows = []
    observed = float(time[-1])
    horizons = list(protocol["prefix_taus"])
    # Every recorded trajectory has an observed endpoint, including when a
    # composed protocol's aggregate stopping flag came from a micro-only part.
    # Keep that endpoint alongside requested prefixes without extrapolating.
    if not any(abs(h - observed) < 1e-9 for h in horizons):
        horizons.append(observed)
    unobserved = ",".join(str(h) for h in protocol["prefix_taus"] if h > observed + 1e-9)
    for name, values in energies.items():
        long = release_clock(time, values)
        alternate = release_clock(time, values, plateau=float(np.median(values[-max(1, len(values) // 5) :])))
        for horizon in sorted(horizons):
            if horizon > time[-1] + 1e-9:
                continue
            grid = np.r_[time[time < horizon], horizon]
            clock = release_clock(grid, np.interp(grid, time, values), plateau=long.plateau)
            rows.append(
                {
                    **md,
                    "channel": name,
                    "horizon_tau": horizon,
                    "mean_tau": clock.area,
                    "t50_tau": clock.t50,
                    "plateau": long.plateau,
                    "amplitude": long.amplitude,
                    "reference_horizon_tau": float(time[-1]),
                    "is_observed_endpoint": abs(horizon - observed) < 1e-9,
                    "unobserved_prefix_taus": unobserved,
                    "plateau_confirmed": check(time, values, protocol),
                    "status": long.status,
                    "rebound": clock.rebound,
                    "negative_area": clock.negative_area,
                    "tail20_mean_tau": alternate.area,
                    "tail20_relative_change": abs(alternate.area / long.area - 1) if long.area > 0 else np.nan,
                    "fraction_of_long_area": clock.area / long.area if long.area > 0 else np.nan,
                }
            )
    return rows


def measure_tables(cases, tasks, protocol):
    clocks, comparisons, snapshots = [], [], []
    for case in cases:
        task = tasks[case["source"].removesuffix(".npz")]
        clocks.extend(
            clock_rows(
                case["tau"],
                {n: case[n + "_energy"] for n in ("node", "edge")},
                protocol,
                {
                    **metadata(case),
                    **case_terminal_peaks(case),
                    "id": task["id"],
                    "roles": ",".join(task["roles"]),
                    "planned_maximum_tau": task["parameters"]["horizon"],
                    "stopped_early": bool(case["diagnostics"].get("converged", False)),
                    "stop_reason": case["diagnostics"].get("stop_reason", ""),
                },
            )
        )
    # Fixed-r alpha collapse uses raw energies; no endpoint alignment.
    selected = [c for c in cases if "scaling" in tasks[c["source"].removesuffix(".npz")]["roles"]]
    comparisons = scaling_rows(selected)
    groups = defaultdict(list)
    for c in selected:
        groups[key(c, ("alpha",)) + (c.get("initial_specification", "default"),)].append(c)
    for members in groups.values():
        ref = min(members, key=lambda c: c["alpha"])
        for c in members:
            if c is ref:
                continue
            rt = np.asarray(ref["snapshot_time"]) * ref["alpha"]
            ct = np.asarray(c["snapshot_time"]) * c["alpha"]
            for i, tau in enumerate(ct):
                hits = np.flatnonzero(np.isclose(rt, tau, atol=1e-9, rtol=0))
                if len(hits) and tau > 0:
                    j = hits[0]
                    snapshots.append(
                        {
                            **metadata(c),
                            "id": c["source"].removesuffix(".npz"),
                            "reference_id": ref["source"].removesuffix(".npz"),
                            "reference_initial_specification": ref.get("initial_specification", "default"),
                            "reference_request_specification": ref.get("request_specification", "default"),
                            "reference_alpha": ref["alpha"],
                            "tau": float(tau),
                            **compare_fields(
                                {"rho": c["snapshot_rho"][i], "edge": c["snapshot_edge"][i]},
                                {"rho": ref["snapshot_rho"][j], "edge": ref["snapshot_edge"][j]},
                            ),
                        }
                    )
    # Single-factor numerical checks; do not mix grid and alpha controls.
    numerics = []
    selected = [c for c in cases if "numerics" in tasks[c["source"].removesuffix(".npz")]["roles"]]
    groups = defaultdict(list)
    for c in selected:
        groups[key(c, ("bins", "quadrature", "dt")) + (c.get("initial_specification", "default"),)].append(c)
    for members in groups.values():
        base = next(
            (
                c
                for c in members
                if c["dt"] == 1
                and c["bins"]
                == protocol.get("numerical_baseline", {}).get("bins", 21 if protocol["prefix_taus"][-1] < 1 else 161)
                and c["quadrature"]
                == protocol.get("numerical_baseline", {}).get("quadrature", 3 if protocol["prefix_taus"][-1] < 1 else 9)
            ),
            None,
        )
        if base is None:
            continue
        for c in members:
            for n in ("node", "edge"):
                distance = curve_distance(base["tau"], base[n + "_energy"], c["tau"], c[n + "_energy"])
                comparison_horizon = distance.pop("horizon")
                numerics.append(
                    {
                        **metadata(c),
                        "id": c["source"].removesuffix(".npz"),
                        "reference_id": base["source"].removesuffix(".npz"),
                        "reference_initial_specification": base.get("initial_specification", "default"),
                        "reference_request_specification": base.get("request_specification", "default"),
                        "channel": n,
                        "is_reference": c is base,
                        "reference_bins": base["bins"],
                        "reference_quadrature": base["quadrature"],
                        "reference_dt": base["dt"],
                        "reference_observed_horizon_tau": float(base["tau"][-1]),
                        "observed_horizon_tau": float(c["tau"][-1]),
                        "distance_horizon_tau": comparison_horizon,
                        "final_fields_at_own_observed_endpoints": True,
                        **peak_comparison(case_terminal_peaks(c), case_terminal_peaks(base)),
                        "area_reference": "own_endpoint",
                        "area_horizon_policy": "each_observed_endpoint",
                        "release_clock_diagnostic": True,
                        **residual_area_comparison(base["tau"], base[n + "_energy"], c["tau"], c[n + "_energy"]),
                        **energy_curve_comparison(base["tau"], base[n + "_energy"], c["tau"], c[n + "_energy"],
                                                  window_policy="pair_max_last_value"),
                        **distance,
                        **compare_fields(
                            {"rho": base["final_rho"], "edge": base["final_edge"]},
                            {"rho": c["final_rho"], "edge": c["final_edge"]},
                        ),
                    }
                )
    closure = scaling_rows(
        [c for c in cases if "closure" in tasks[c["source"].removesuffix(".npz")]["roles"]], population=True
    )
    return clocks, comparisons, snapshots, numerics, closure


def micro_tables(records, protocol):
    conditional, pooled, contrasts, branches, snapshots = [], [], [], [], []
    grouped = defaultdict(list)
    hashes = defaultdict(set)
    process_controls = defaultdict(list)
    for record in records:
        task, result = record["task"], record["result"]
        p = task["parameters"]
        cohort = task.get("analysis_cohort", "")
        hashes[(cohort, p["population"], task["initial_seed"])].add(result["initial_hash"])
        grouped[key(p) + (cohort, task["initial"])].append(record)
        process_controls[key(p, ("bins", "quadrature", "opinion_method")) + (cohort, task["initial"], task["branch"])].append(record)
        micro, pair = result["frames"], result["pair"]["frames"]
        mt = np.array([f["time"] for f in micro]) * p["alpha"]
        pt = np.array([f["time"] for f in pair]) * p["alpha"]
        row = {
            **task_metadata(task),
            "id": task["id"],
            "initial": task["initial"],
            "branch": task["branch"],
            "horizon_tau": float(mt[-1]),
            "micro_variance": micro[-1]["exact_variance"],
            "micro_discordant": micro[-1]["exact_discordant"],
            "pair_variance": pair[-1]["variance"],
            "pair_discordant": pair[-1]["discordant"],
            "micro_pairing_excess": pairing_excess(micro[-1], p["epsilon"], p["bins"]),
            "pair_pairing_excess": pairing_excess(pair[-1], p["epsilon"], p["bins"]),
            **peak_comparison(frame_terminal_peaks(micro[-1], record.get("micro_task", task)["parameters"], microscopic=True),
                              frame_terminal_peaks(pair[-1], p)),
            **compare_fields(
                dict(zip(("rho", "edge"), comparison_fields(micro[-1], p["bins"]))),
                dict(zip(("rho", "edge"), comparison_fields(pair[-1], p["bins"]))),
            ),
        }
        for n in ("node", "edge"):
            row[n + "_energy_relative_gap"] = curve_distance(
                pt, [f[n + "_energy"] for f in pair], mt, [f["exact_" + n + "_energy"] for f in micro]
            )["relative_max"]
        branches.append(row)
        pair_by_step = {f["step"]: f for f in pair if np.asarray(f.get("edge", [])).size}
        for f in micro:
            if np.asarray(f.get("edge", [])).size and f["step"] in pair_by_step:
                snapshots.append(
                    {
                            **task_metadata(task),
                        "initial": task["initial"],
                        "branch": task["branch"],
                        "tau": f["time"] * p["alpha"],
                        **compare_fields(
                            dict(zip(("rho", "edge"), comparison_fields(f, p["bins"]))),
                            dict(zip(("rho", "edge"), comparison_fields(pair_by_step[f["step"]], p["bins"]))),
                        ),
                    }
                )
    if any(len(h) != 1 for h in hashes.values()):
        raise ValueError("initial state changed under recommendation/mesh/process control")
    for members in process_controls.values():
        ref = members[0]["result"]["frames"]
        for record in members[1:]:
            for n in ("node", "edge"):
                a = np.array([(f["time"], f["exact_" + n + "_energy"]) for f in ref])
                b = np.array([(f["time"], f["exact_" + n + "_energy"]) for f in record["result"]["frames"]])
                if (
                    a.shape != b.shape
                    or not np.array_equal(a[:, 0], b[:, 0])
                    or not np.allclose(a[:, 1], b[:, 1], atol=1e-12, rtol=0)
                ):
                    raise ValueError("mesh/quadrature changed the underlying microscopic process")
    cohort_samples = {}
    population_groups = defaultdict(list)
    for group, members in sorted(grouped.items()):
        members.sort(key=lambda r: r["task"]["branch"])
        task = members[0]["task"]
        p = task["parameters"]
        first = members[0]["result"]
        time = np.array([f["time"] for f in first["frames"]]) * p["alpha"]
        matrices = {
            n: np.array([[f["exact_" + n + "_energy"] for f in r["result"]["frames"]] for r in members])
            for n in ("node", "edge")
        }
        if len({r["task"]["process_seed"] for r in members}) != len(members):
            raise ValueError("duplicate process seeds")
        if any(
            not np.array_equal(time, np.array([f["time"] for f in r["result"]["frames"]]) * p["alpha"]) for r in members
        ):
            raise ValueError("cohort time grids differ")
        pair = first["pair"]["frames"]
        pt = np.array([f["time"] for f in pair]) * p["alpha"]
        reference = {n: np.interp(time, pt, [f[n + "_energy"] for f in pair]) for n in ("node", "edge")}

        def pair_hash(result):
            return (
                result["pair_frames_fingerprint"]
                if "pair_frames_fingerprint" in result
                else content_fingerprint(result["pair"]["frames"])
            )

        if any(pair_hash(r["result"]) != pair_hash(first) for r in members):
            raise ValueError("deterministic pair trajectory changed with process seed")
        weights = bootstrap_weights(len(members), protocol)
        md = {
            **task_metadata(task),
            "initial": task["initial"],
            "initial_hash": first["initial_hash"],
            "processes": len(members),
            "process_seeds": ",".join(str(r["task"]["process_seed"]) for r in members),
            "uncertainty": "conditional on fixed initial graph/opinions",
        }
        pair_clocks = {n: release_clock(time, y) for n, y in reference.items()}
        for plateaus in (None, {n: c.plateau for n, c in pair_clocks.items()}):
            stat, sample = clock_statistics(
                time,
                matrices["node"],
                matrices["edge"],
                weights,
                confidence=protocol["confidence_level"],
                plateaus=plateaus,
            )
            row = {
                **md,
                **stat,
                "time_units": "tau=alpha*t",
                "micro_plateau_confirmed": all(check(time, m.mean(0), protocol) for m in matrices.values()),
                "pair_plateau_confirmed": all(check(time, y, protocol) for y in reference.values()),
                "release_clock_diagnostic": True,
            }
            for n, c in pair_clocks.items():
                row["pair_" + n + "_mean"] = c.area
                row[n + "_release_clock_relative_change"] = abs(stat[n + "_mean"] / c.area - 1) if c.area > 0 else np.nan
            row["pair_edge_to_node"] = (
                pair_clocks["edge"].area / pair_clocks["node"].area if pair_clocks["node"].area > 0 else np.nan
            )
            conditional.append(row)
            if plateaus is None:
                cohort_samples[group] = (row, sample)
        population_groups[group[:-1]].append((md, time, matrices, members))
    # Same resampling draws across recommendations preserve paired contrasts.
    for group, (row, sample) in cohort_samples.items():
        if row["recommender"] == "random":
            continue
        baseline_key = list(group)
        baseline_key[1] = "random"
        baseline_key[2] = 1.0
        other = cohort_samples.get(tuple(baseline_key))
        if other:
            baseline, base_sample = other
            if row["process_seeds"] != baseline["process_seeds"]:
                continue  # Partial designs cannot claim paired recommendation intervals.
            for metric in ("node", "edge", "edge_to_node"):
                contrasts.append(
                    {
                        **metadata(row),
                        "initial": row["initial"],
                        "metric": metric,
                        "difference": row[metric + "_mean"] - baseline[metric + "_mean"],
                        "reference": "Random; shared initial state and paired process seeds",
                        **paired_difference(
                            sample[metric],
                            base_sample[metric],
                            confidence=protocol["confidence_level"],
                            identifiable=row["processes"] > 1,
                        ),
                    }
                )
    branch_by_id = {r["id"]: r for r in branches}
    for members in population_groups.values():
        md, time, _, _ = members[0]
        if any(not np.array_equal(time, m[1]) for m in members):
            raise ValueError("population initial-state time grids differ")
        sizes = [len(m[3]) for m in members]
        weights = hierarchical_weights(sizes, protocol)
        matrices = {n: np.concatenate([m[2][n] for m in members]) for n in ("node", "edge")}
        # Point estimate gives equal weight to initial states, including partial designs.
        means = {n: np.array([m[2][n].mean(0) for m in members]) for n in ("node", "edge")}
        stat, _ = clock_statistics(
            time, matrices["node"], matrices["edge"], weights, confidence=protocol["confidence_level"]
        )
        points, _ = clock_statistics(time, means["node"], means["edge"], np.full((1, len(members)), 1 / len(members)))
        row = {
            **metadata(md),
            **stat,
            "initials": len(members),
            "branches": sum(sizes),
            "uncertainty": "independent initial states, then conditional processes",
            "plateau_confirmed": all(check(time, v.mean(0), protocol) for v in means.values()),
        }
        for metric in ("node", "edge", "edge_to_node"):
            row[metric + "_mean"] = points[metric + "_mean"]
            if len(members) < 2:
                row[metric + "_lower"] = row[metric + "_upper"] = None
        for metric in (
            "micro_variance",
            "micro_discordant",
            "pair_variance",
            "pair_discordant",
            "micro_pairing_excess",
            "pair_pairing_excess",
            "node_w1",
            "edge_hellinger",
        ):
            clusters = [[branch_by_id[r["task"]["id"]][metric] for r in m[3]] for m in members]
            stats = clustered_interval(clusters, weights, confidence=protocol["confidence_level"])
            row.update({metric + "_" + k: v for k, v in stats.items()})
        pooled.append(row)
    return conditional, pooled, contrasts, branches, snapshots


def conditional_energy_gap_rows(records, protocol, tables):
    """All-process conditional-mean discrepancies, independently of peak grouping."""
    grouped = defaultdict(list)
    for record in records:
        task, result = record["task"], record["result"]
        if "matched" in task["roles"] and "pair" in result:
            grouped[(key(task["parameters"]), task.get("analysis_cohort", ""), result["initial_hash"])].append(record)
    for members in grouped.values():
        members.sort(key=lambda record: record["task"]["process_seed"])
        first = members[0]
        task, result = first["task"], first["result"]
        time = np.asarray([frame["time"] for frame in result["frames"]]) * task["parameters"]["alpha"]
        pair = result["pair"]["frames"]
        pair_time = np.asarray([frame["time"] for frame in pair]) * task["parameters"]["alpha"]
        if len({record["task"]["process_seed"] for record in members}) != len(members):
            raise ValueError("duplicate processes in conditional energy comparison")
        if any(not np.array_equal(time, np.asarray([frame["time"] for frame in record["result"]["frames"]])
                                  * record["task"]["parameters"]["alpha"]) for record in members):
            raise ValueError("conditional energy process time grids differ")
        pair_fingerprint = content_fingerprint(pair)
        if any(content_fingerprint(record["result"]["pair"]["frames"]) != pair_fingerprint
               for record in members[1:]):
            raise ValueError("deterministic prediction changed across conditional processes")
        weights = bootstrap_weights(len(members), protocol)
        md = {**task_metadata(task), "initial": task["initial"], "initial_hash": result["initial_hash"],
              "process_seeds": ",".join(str(record["task"]["process_seed"]) for record in members),
              "source_task_ids": ",".join(record["task"].get("source_task_id", record["task"]["id"])
                                           for record in members),
              "comparison_scope": "all_processes_conditional_mean", "time_units": "tau=alpha*t",
              "uncertainty": "conditional whole-process bootstrap"}
        for channel in ("node", "edge"):
            matrix = np.asarray([[frame["exact_" + channel + "_energy"] for frame in record["result"]["frames"]]
                                 for record in members])
            prediction = np.asarray([frame[channel + "_energy"] for frame in pair])
            summary, _ = conditional_energy_gap_statistics(time, matrix, pair_time, prediction, weights,
                                                            confidence=protocol["confidence_level"])
            tables.add("conditional_energy_gaps", {**md, "channel": channel, **summary})


def recommendation_rows(clocks):
    endpoint = [r for r in clocks if "effects" in r["roles"].split(",") and r["is_observed_endpoint"]]
    groups: dict[tuple, dict[str, Any]] = defaultdict(dict)
    for r in endpoint:
        groups[tuple((k, r[k]) for k in (*KEYS, *METHOD_KEYS, "initial_specification", "request_specification")
                     if k in r)][r["channel"]] = r
    ratios = {}
    for identity, channels in groups.items():
        if {"node", "edge"} <= channels.keys():
            node, edge = channels["node"], channels["edge"]
            value = (
                np.log(edge["mean_tau"] / node["mean_tau"]) if min(edge["mean_tau"], node["mean_tau"]) > 0 else np.nan
            )
            ratios[identity] = {
                **dict(identity),
                **{k: v for k, v in node.items() if k.startswith("terminal_peak_")},
                "delta": float(value),
                "confirmed": bool(node["plateau_confirmed"] and edge["plateau_confirmed"]),
                "observed_horizon_tau": node["reference_horizon_tau"],
            }
    for identity, row in ratios.items():
        base = dict(identity)
        base.update(recommender="random", steepness=1.0)
        reference = ratios.get(tuple((k, base[k]) for k, _ in identity))
        row["shift"] = row["delta"] - reference["delta"] if reference else np.nan
        row["shift_confirmed"] = bool(row["confirmed"] and reference and reference["confirmed"])
    return list(ratios.values())


def merge_tables(parts, destination):
    tables = defaultdict(list)
    for part in parts:
        for name in part.names():
            tables[name].append(part)
    for name, sources in tables.items():
        destination.concatenate(name, sources)


def code_identity(functions):
    from common.io.tables import parse_csv_scalar
    from common.numerics.distributions import hellinger
    from common.storage import documents as document_codec
    from theory import variation

    from . import storage as observation_storage

    libraries = (
        bootstrap_weights,
        variation.with_loio,
        clock_statistics,
        release_clock,
        curve_distance,
        energy_curve_comparison,
        residual_area_comparison,
        compare_fields,
        hellinger,
        actual_fields,
        comparison_fields,
        case_terminal_peaks,
        solver_observations.display_peaks,
        solver_observations.tables,
    )

    return {
        **({"energy_gap_calculations": {
            function.__module__: sha(Path(inspect.getfile(function)))
            for function in (conditional_energy_gap_statistics, energy_curve_comparison)
        }} if any(function in (conditional_energy_gap_rows, matched_peak_bands) for function in functions) else {}),
        "functions": {f.__name__: fingerprint(inspect.getsource(f)) for f in (*functions, key, metadata, method_identity, pairing_excess)},
        "readers": {
            f.__qualname__: fingerprint(inspect.getsource(f))
            for f in (
                Bundle.case,
                Bundle.record,
                Bundle.frames,
                Bundle.matrices,
                parse_csv_scalar,
                compact_record,
                retain_projection,
            )
        },
        "reader_sources": {Bundle.__module__: sha(Path(inspect.getfile(Bundle)))},
        "libraries": {f.__module__: sha(Path(inspect.getfile(f))) for f in libraries},
        "storage_codecs": {Path(inspect.getfile(module)).name: sha(Path(inspect.getfile(module)))
                           for module in (document_codec, observation_storage)},
        "parameter_columns": (*KEYS, *METHOD_KEYS),
        "numpy_version": np.__version__,
    }


def scaling_display(rows):
    grouped: dict[tuple, dict[str, Any]] = {}
    keys = ("dynamics", "recommender", "steepness", "epsilon", "r", "alpha", "reference_alpha",
            "degree", "recommendations", "opinion_tolerance", "population", "bins", "quadrature", "dt",
            "horizon", "record_tau", "initial_specification")
    for row in rows:
        identity = (*tuple(row.get(k) for k in keys), *method_identity(row))
        point = grouped.setdefault(identity, {**{k: row[k] for k in (*keys, *METHOD_KEYS) if k in row}, "relative_max": 0.0})
        point["relative_max"] = max(point["relative_max"], row["relative_max"])
    return list(grouped.values())


def analyze(directory=None, output=None, *, force=False, sources=()):
    """Incremental analysis from raw records or portable SQLite observations."""
    if sources:
        from .composition import compose_sources

        if output is None:
            raise ValueError("composed analysis requires an explicit output directory")
        selected = [*([str(directory)] if directory is not None else []), *sources]
        directory = compose_sources(selected, output, force=force)
    if directory is None:
        raise ValueError("analyze requires a dataset or source selectors")
    directory = Path(directory).resolve()
    output = Path(output).resolve() if output else directory
    with session_lock(output / ".analysis-control"):
        return compute_analysis(directory, output, force=force)


def compute_analysis(directory, output, *, force):
    if any((directory / kind / "raw").is_dir() for kind in ("measure", "micro", "pair")):
        export_raw(directory, output, force=force)
    elif (directory / DATABASE).is_file():
        if output != directory:
            output.mkdir(parents=True, exist_ok=True)
            for name in ("plan.json", "data_manifest.json"):
                shutil.copy2(directory / name, output / name)
            if (directory / "composition.json").is_file():
                shutil.copy2(directory / "composition.json", output / "composition.json")
            with DocumentStore(directory / DATABASE, readonly=True) as original:
                original.backup(output / DATABASE)
    elif (directory / "data_manifest.json").is_file():
        if output == directory:
            raise ValueError("legacy CSV observations require a separate output directory for SQLite conversion")
        from .composition import compose_sources

        compose_sources([str(directory)], output, force=force)
    else:
        raise FileNotFoundError("analyze needs native records or a portable observations database")
    bundle = Bundle(output)
    plan, tasks = bundle.plan, bundle.analysis_tasks()
    protocol = plan["analysis_protocol"]
    documents = DocumentStore(output / DATABASE)
    cache = DBArtifactCache(documents, force=force)
    stage = ArtifactStage(documents)
    parts = []
    horizons = []
    early = 0
    native_fields = {
        "final_rho", "final_edge", "final_native_positions", "final_native_masses", "final_native_edge",
        "snapshot_moving_ledger_steps", "snapshot_moving_ledgers_json",
    }
    loaded_measure = {}
    terminal_peak_cache: dict[str, Any] = {}

    def load_case(task, fields):
        case = bundle.case(task, fields=fields)
        case["initial_specification"] = fingerprint({
            k: v for k, v in task.get("request_options", {}).items() if k.startswith("initial_")
        })
        case["request_specification"] = fingerprint(task.get("request_options", {}))
        case.update(case_terminal_peaks(case))
        return case

    try:
        measure_groups = defaultdict(list)
        micro_groups = defaultdict(list)
        for t in tasks.values():
            if t.get("source_task_id", t["id"]) not in bundle.manifest["records"]:
                continue
            p = t["parameters"]
            if t["kind"] == "measure":
                measure_groups[
                    (*tuple(p[k] for k in ("dynamics", "recommender", "steepness", "epsilon", "ratio")), *method_identity(p))
                ].append(t)
            elif t["kind"] == "micro" and bundle.has_pair(t):
                micro_groups[key(p, ("recommender", "steepness")) + (t.get("analysis_cohort", ""),)].append(t)
        for members in measure_groups.values():

            def produce(path):
                cases = []
                for t in members:
                    fields: set[str] = set(native_fields)
                    if "scaling" in t["roles"]:
                        fields.update(("snapshot_time", "snapshot_rho", "snapshot_edge"))
                    if "numerics" in t["roles"]:
                        fields.update(("final_rho", "final_edge"))
                    case = load_case(t, fields)
                    loaded_measure[t["id"]] = case
                    cases.append(case)
                rows = measure_tables(cases, tasks, protocol)
                for name, values in zip(
                    ("mean_release", "scaling", "scaling_states", "numerics", "nominal_population_closure"), rows
                ):
                    if values:
                        path.write(name, values)
                native = solver_observations.tables(cases, protocol)
                for name, values in zip(("solver_summary", "solver_energy"), native[:2]):
                    if values:
                        path.write(name, values)
                compression = solver_observations.compression_rows(cases)
                if compression:
                    path.write("solver_compression", compression)
                path.put_summary(
                    {
                        "horizons": [float(c["tau"][-1]) for c in cases],
                        "early": sum(bool(c["diagnostics"].get("converged", False)) for c in cases),
                    },
                )

            part = cache.materialize(
                "measure",
                {
                    "tasks": members,
                    "files": bundle.dependencies(members),
                    "protocol": protocol,
                    "code": code_identity((measure_tables, clock_rows, check, scaling_rows,
                                           solver_observations.tables, solver_observations.compression_rows,
                                           solver_observations.actual_final, solver_observations.display_peaks)),
                },
                produce,
            )
            parts.append(part)
            info = part.get_summary()
            horizons.extend(info["horizons"])
            early += info["early"]
        native_groups = defaultdict(list)
        for task in tasks.values():
            if task["kind"] == "measure" and task["id"] in bundle.manifest["records"]:
                p = task["parameters"]
                initial = fingerprint({k: v for k, v in task.get("request_options", {}).items() if k.startswith("initial_")})
                request = fingerprint(task.get("request_options", {}))
                native_groups[(*tuple(p[k] for k in solver_observations.PHYSICAL), initial, request)].append(task)
        for members in native_groups.values():
            if not {"measure", "measure_moving"}.issubset({t["parameters"].get("opinion_method", "measure") for t in members}):
                continue

            def produce(path):
                cases = [loaded_measure[t["id"]] if t["id"] in loaded_measure else load_case(t, native_fields) for t in members]
                rows = solver_observations.comparison_rows(cases)
                if rows:
                    path.write("solver_method_comparisons", rows)

            parts.append(cache.materialize("solver_method_comparisons", {
                "tasks": members, "files": bundle.dependencies(members), "protocol": protocol,
                "code": code_identity((solver_observations.comparison_rows, solver_observations.actual_final, solver_observations.w1)),
            }, produce))
        for index, members in enumerate(micro_groups.values()):
            loaded = {}

            def get_records(fields=True):
                if fields not in loaded:
                    pair_cache: dict[Any, Any] = {}
                    loaded[fields] = [bundle.record(t, pair_cache=pair_cache, fields=fields) for t in members]
                    if fields:
                        loaded[fields] = [compact_record(r) for r in loaded[fields]]
                return loaded[fields]

            for name, function, fields, settings in (
                ("micro_summaries", micro_tables, True, protocol),
                (
                    "matched_curves",
                    matched_bands,
                    False,
                    {k: protocol[k] for k in ("bootstrap_seed", "bootstrap_samples", "confidence_level")},
                ),
                (
                    "representative_fields",
                    representative_fields,
                    True,
                    {k: protocol[k] for k in ("main_snapshot_tau", "matched_population")},
                ),
                ("population_variation", population_variation, True, {}),
                ("matched_peak_groups", matched_peak_bands, frozenset({"rho", "positions", "microscopic_opinions"}),
                 {k: protocol[k] for k in ("bootstrap_seed", "bootstrap_samples", "confidence_level")}),
                ("conditional_energy_gaps", conditional_energy_gap_rows, False,
                 {k: protocol[k] for k in ("bootstrap_seed", "bootstrap_samples", "confidence_level")}),
            ):
                enabled = (
                    name == "micro_summaries"
                    or (name == "conditional_energy_gaps" and any("matched" in t["roles"] for t in members))
                    or (name == "matched_peak_groups" and any("matched" in t["roles"] for t in members))
                    or (name == "matched_curves" and any("matched" in t["roles"] for t in members))
                    or (name == "population_variation" and any("population" in t["roles"] for t in members))
                    or (
                        name == "representative_fields"
                        and protocol.get("main_snapshot_tau") is not None
                        and protocol.get("matched_population") is not None
                        and any(
                            "population" in t["roles"]
                            and t["initial"] == 0
                            and t["parameters"]["population"] == protocol["matched_population"]
                            and t["parameters"]["dynamics"] == "hk"
                            and t["parameters"]["recommender"] == "opinion_random"
                            and t["parameters"]["steepness"] == 4
                            for t in members
                        )
                    )
                )
                if not enabled:
                    continue
                if name in ("micro_summaries", "representative_fields", "population_variation"):
                    if any(r.get("micro_task", r["task"])["parameters"]["bins"] != r["task"]["parameters"]["bins"]
                           for r in get_records(True)):
                        continue  # Cross-grid reuse is an energy comparison, not a reprojected microscopic CDF.
                if name == "micro_summaries":
                    full = get_records(True)
                    required = {"rho", "edge", "exact_variance", "exact_discordant"}
                    pair_required = {"rho", "edge", "variance", "discordant"}
                    if any(not required.issubset(r["result"]["frames"][-1])
                           or not pair_required.issubset(r["result"]["pair"]["frames"][-1]) for r in full):
                        continue
                if name == "representative_fields":
                    at = protocol["main_snapshot_tau"]
                    if any(not any(np.asarray(f.get("edge", [])).size and np.isclose(
                        f["time"] * r["task"]["parameters"]["alpha"], at
                    ) for f in frames) for r in get_records(True)
                        for frames in (r["result"]["frames"], r["result"]["pair"]["frames"])):
                        continue

                def produce(path):
                    records = get_records(fields)
                    if name == "micro_summaries":
                        for table, values in zip(
                            (
                                "conditional_means",
                                "population",
                                "recommendation_contrasts",
                                "micro_branches",
                                "micro_states",
                            ),
                            micro_tables(records, protocol),
                        ):
                            if values:
                                path.write(table, values)
                    else:
                        with Tables(path) as tables:
                            if name == "population_variation":
                                cast(Callable[..., Any], function)(records, tables)
                            elif name == "matched_peak_groups":
                                matched_peak_bands(records, protocol, tables, peak_cache=terminal_peak_cache)
                            else:
                                cast(Callable[..., Any], function)(records, protocol, tables)

                functions: tuple[Callable[..., Any], ...] = (function,)
                if name == "micro_summaries":
                    functions += (key, metadata, pairing_excess, check)
                part = cache.materialize(
                    name,
                    {
                        "tasks": members,
                        "files": bundle.dependencies(members, fields=fields),
                        "protocol": settings,
                        "code": code_identity(functions),
                    },
                    produce,
                )
                parts.append(part)
            print(
                f"SQLite analysis {index + 1}/{len(micro_groups)} configurations; cache {cache.hits} reused, {cache.computed} computed",
                flush=True,
            )
        independent = [
            t for t in tasks.values()
            if t.get("source_task_id", t["id"]) in bundle.manifest["records"]
            and t["kind"] == "pair"
        ]
        micro_sources = {t.get("source_task_id", t["id"]): t for t in tasks.values() if t["kind"] == "micro"}
        for identifier, view in sorted(micro_sources.items()):
            if identifier not in bundle.manifest["records"]:
                continue
            source = {**bundle.tasks[identifier], "unpaired": True}
            if "micro_producer" in view:
                source.update(analysis_cohort=fingerprint({"micro": view["micro_producer"]}),
                              micro_producer=view["micro_producer"], pair_producer="", initial=view["initial"])
            independent.append(source)
        if independent:
            def produce(path):
                with Tables(path) as tables:
                    independent_observations(bundle, independent, tables)

            parts.append(cache.materialize("independent_observations", {
                "tasks": independent, "files": bundle.dependencies(independent, fields=False),
                "code": code_identity((independent_observations,)),
            }, produce))
        micro_population_groups = defaultdict(list)
        for task in independent:
            if task["kind"] == "micro" and "population" in task["roles"]:
                micro_population_groups[(key(task["parameters"]), task.get("analysis_cohort", ""),
                                         str(task.get("micro_stopping", {})))].append(task)
        for members in micro_population_groups.values():
            expected = [task for task in bundle.tasks.values() if task["kind"] == "micro"
                        and "population" in task["roles"] and task["parameters"] == members[0]["parameters"]]

            def produce(path):
                records = [bundle.record(task, fields=True) for task in members]
                with Tables(path) as tables:
                    micro_population_observations(records, tables, expected_tasks=expected)

            parts.append(cache.materialize("micro_population", {
                "tasks": members, "expected_tasks": expected,
                "files": bundle.dependencies(members, fields=True),
                "code": code_identity((micro_population_observations, micro_variation_components,
                                       comparison_fields, actual_fields)),
            }, produce))
            # These finite-window response functionals belong to analysis, not
            # the renderer. Older fixed-step population studies retain their
            # original tables and do not acquire natural-stop semantics.
            if (members[0].get("micro_stopping") == {"mode": "ehk_natural"}
                    and len(members) == 16
                    and {(t["initial"], t["branch"]) for t in members}
                    == {(g, b) for g in range(4) for b in range(4)}):

                def produce_release(path):
                    records = [bundle.record(task, fields=("rho", "edge", "microscopic_opinions"))
                               for task in members]
                    for name, values in population_release_tables(records, task_metadata(members[0])).items():
                        path.write(name, values)

                parts.append(cache.materialize("population_release", {
                    "tasks": members, "files": bundle.dependencies(members, fields=True),
                    "code": code_identity((population_release_tables, process_observation, summaries,
                                           excess_concordance, tail_count, micro_endpoint)),
                }, produce_release))
        relaxation_sources = []
        if "relaxation" in protocol:
            from .relaxation_analysis import aggregate, materialize

            blocks, relaxation_sources = materialize(bundle, cache, code_identity)
            parts.extend(blocks)
        merge_tables(parts, stage)
        clocks = list(stage.rows("mean_release")) if "mean_release" in stage.names() else []
        if relaxation_sources:
            aggregate(stage, blocks, plan, clocks)
        for name, values in (
            ("recommendation", recommendation_rows(clocks)),
            (
                "scaling_display",
                scaling_display(list(stage.rows("scaling"))) if "scaling" in stage.names() else [],
            ),
        ):
            if values:
                stage.write(name, values)
        provenance = [r for r in bundle.manifest["provenance"] if r["kind"] != "pair"]
        pairs = [r for r in bundle.manifest["provenance"] if r["kind"] == "pair"]
        coverage = [
            {
                "id": t["id"],
                "kind": t["kind"],
                "roles": ",".join(t["roles"]),
                "complete": t["id"] in bundle.manifest["records"],
            }
            for t in bundle.tasks.values()
        ]
        for name, rows in (("coverage", coverage), ("provenance", provenance), ("pair_provenance", pairs)):
            if rows:
                stage.write(name, rows)
        comparison_sources = []
        for task in tasks.values():
            if task["kind"] != "micro" or not bundle.has_pair(task):
                continue
            source_id = task.get("source_task_id", task["id"])
            if source_id not in bundle.manifest["records"]:
                continue
            entry = bundle.manifest["records"][source_id]
            comparison_sources.append({
                **task_metadata(task), "id": task["id"], "micro_task_id": source_id,
                "pair_task_id": task.get("pair_id", entry.get("pair_id", "")),
                "initial_hash": entry["initial_hash"], "initial": task["initial"],
                "source_initial": task.get("source_initial", task["initial"]),
                "process_seed": task["process_seed"],
            })
        if comparison_sources:
            stage.write("comparisons", comparison_sources)
        conditional_count = sum(1 for _ in stage.rows("conditional_means")) if "conditional_means" in stage.names() else 0
        summary: EvidenceReport = {
            "schema": 1,
            "profile": plan["profile"],
            "plan_fingerprint": plan["plan_fingerprint"],
            **task_coverage(plan["tasks"], bundle.manifest["records"]),
            "measure": sum(t["kind"] == "measure" and t["id"] in bundle.manifest["records"] for t in bundle.tasks.values()),
            "micro": sum(t["kind"] == "micro" and t["id"] in bundle.manifest["records"] for t in bundle.tasks.values()),
            "pair": sum(t["kind"] == "pair" and t["id"] in bundle.manifest["records"] for t in bundle.tasks.values()),
            "matched_comparisons": sum(t["kind"] == "micro" and bundle.has_pair(t) for t in tasks.values()),
            "early_stopped_measure": early,
            "observed_measure_horizon_range": [min(horizons), max(horizons)] if horizons else [],
            "conditional_cohorts": conditional_count // 2,
            "confirmed_measure_rows": sum(r["plateau_confirmed"] for r in clocks),
            "analysis_protocol": protocol,
            "bindings": bundle.manifest["bindings"],
            "initial_and_process_controls": "passed",
            "claim_scope": "finite-window response, conditional validation, finite-N structure and variability",
        }
        if relaxation_sources:
            if "relaxation_comparisons" in stage.names():
                summary["matched_comparisons"] += sum(1 for _ in stage.rows("relaxation_comparisons"))
            if "relaxation_clocks" in stage.names():
                summary["conditional_cohorts"] += sum(r["model"] == "micro" for r in stage.rows("relaxation_clocks"))
            summary["claim_scope"] = "Finite-window conditional response and eligibility ablations on shared initial states"
        stage.publish(namespace="theory-analysis", key="tables")
        atomic_json(output / "report.json", summary)
        (output / "report.md").write_text(
            f"# Theory analysis\n\nProfile: {plan['profile']}; completed {summary['completed']}/{summary['planned']}.\n\n"
            "experiment.sqlite preserves recorded scalar trajectories, actual time grids, native fields and scientific identities. "
            "Provenance paths are never read by plot.\n\n"
            + ("Matched relaxation uses whole-process bootstrap draws paired across policies. Only confirmed stationary "
               "stops may hold energies and cumulative budgets to the analysis horizon. Snapshot, terminal peak and "
               "plateau diagnostics use actual observations. The eligibility ablations cover their short window only.\n\n"
               if relaxation_sources else "")
            + ("Typed document tables contain conditional bootstrap curves, finite-window own-reference areas, numerical comparisons, "
            "population structure and weighted CDF variation components. W/I/B² intervals are LOIO ranges, not 95% CIs. "
            "Negative corrections and near-consensus branches are retained. Structure intervals resample whole initial groups.\n\n"
            "Pure microscopic population tables use each process's actual terminal step; fixed-step summaries require "
            "every selected process to have a recorded observation. Missing later snapshots after early halts are reported "
            "in micro_population_coverage, without carrying terminal states forward.\n\n" if tasks else "")
            + f"Incremental cache: {cache.hits} reused, {cache.computed} computed blocks. "
            "Input hashes, scientific code and analysis protocols determine reuse. --force recomputes all blocks.\n",
            encoding="utf-8",
        )
        from theory import variation

        from . import bundle as bundle_module
        from . import observations

        sources = [Path(__file__), Path(bundle_module.__file__), Path(observations.__file__), Path(variation.__file__)]
        sources.extend(relaxation_sources)
        atomic_json(
            output / "analysis_manifest.json",
            {
                "schema": 1,
                "plan_fingerprint": plan["plan_fingerprint"],
                "data_manifest_sha256": sha(output / "data_manifest.json"),
                "report_sha256": sha(output / "report.json"),
                "storage": "sqlite-documents-v1",
                "database": DATABASE,
                "tables": stage.fingerprints(),
                "sources": {str(p): sha(p) for p in sources},
                "cache": {"reused": cache.hits, "computed": cache.computed, "forced": force},
                "variation_protocol": {
                    "norm": "dx sum(node CDF²); dx² sum(joint edge CDF²)",
                    "components": "MSE=W+B²; I=V_P+H+2C",
                    "uncertainty": "LOIO range; not a confidence interval",
                    "negative_corrections": "retained",
                    "structure_intervals": "95% whole-initial-group bootstrap; exploratory",
                },
                "micro_population_protocol": {
                    "terminal_observation": "each process at its actual recorded terminal step; times may differ",
                    "fixed_step_observation": "only complete balanced recorded cohorts; no terminal-state extrapolation",
                    "components": "within-initial-state W; between-initial-state I corrected by W/R; no prediction",
                    "uncertainty": "structure: whole-initial-group bootstrap; W/I: LOIO sensitivity ranges",
                    "incomplete_observations": "explicit micro_population_coverage; no ensemble estimate",
                },
                "terminal_peak_protocol": TERMINAL_PEAK_PROTOCOL,
                "portable": True,
            },
        )
        print({k: summary[k] for k in ("planned", "completed", "measure", "micro")}, flush=True)
        return summary
    finally:
        bundle.close()
        documents.close()
