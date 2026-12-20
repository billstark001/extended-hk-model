"""Moving-support predictions against one fixed microscopic ensemble per initial state."""

from collections import defaultdict
from itertools import product

import numpy as np

from common.statistics import bootstrap_weights
from theory.energy_statistics import conditional_energy_gap_statistics
from theory.grid_statistics import conditional_w1_statistics, project_node_mass
from theory.release import release_clock
from theory.release.ensemble import clock_statistics

from .protocol import PROTOCOL


def _cohorts(plan, records):
    expected = {t["id"]: t for t in plan["tasks"]}
    if len(expected) != len(plan["tasks"]):
        raise ValueError("duplicate grid task ID in plan")
    groups = defaultdict(list)
    for record in records:
        task = record["task"]
        if expected.pop(task["id"], None) != task:
            raise ValueError("unplanned, duplicate or mismatched grid record")
        groups[task["parameters"]["epsilon"], task["initial"]].append(record)
    keys = list(product(plan["epsilons"], range(plan["initials"])))
    if expected or len(groups) != len(keys) or set(groups) != set(keys) or not keys:
        raise ValueError("incomplete grid audit")

    bins = plan["bins"]
    if len(set(bins)) != len(bins) or plan["reference_bins"] not in bins:
        raise ValueError("prediction meshes must be distinct and contain the reference")
    initial_hashes: dict[int, tuple[int, str]] = {}
    for key in keys:
        members = groups[key]
        micro = [r for r in members if r["task"]["kind"] == "micro_only"]
        pairs = [r for r in members if r["task"]["kind"] == "pair_only"]
        micro.sort(key=lambda r: r["task"]["branch"])
        processes = plan["processes_per_initial"]
        if (
            not micro
            or [r["task"]["branch"] for r in micro] != list(range(processes))
            or len({r["task"]["process_seed"] for r in micro}) != processes
        ):
            raise ValueError("incomplete or duplicate microscopic process cohort")
        by_bins = {r["task"]["parameters"]["bins"]: r for r in pairs}
        if len(members) != processes + len(bins) or set(by_bins) != set(bins):
            raise ValueError("missing or duplicated prediction mesh")
        start = micro[0]["task"]["initial_seed"]
        identity = micro[0]["result"]["initial_hash"]
        if (
            not identity
            or initial_hashes.setdefault(key[1], (start, identity)) != (start, identity)
            or any(r["task"]["initial_seed"] != start or r["result"]["initial_hash"] != identity for r in members)
        ):
            raise ValueError("physical initial state differs within grid comparison")
        p = micro[0]["task"]["parameters"]
        if (
            p["opinion_method"] != "measure_moving"
            or p["horizon"] != plan["horizon_tau"]
            or any(r["task"]["parameters"] != p for r in micro)
            or any(r["task"]["parameters"] != dict(p, bins=b) for b, r in by_bins.items())
        ):
            raise ValueError("prediction mesh must be the only changed physical parameter")
        yield micro, [by_bins[b] for b in bins]
    if len({identity for _, identity in initial_hashes.values()}) != len(initial_hashes):
        raise ValueError("physical initial state reused under distinct initial labels")


def _time(frames, parameters):
    time = np.array([f["time"] for f in frames], float)
    steps = np.array([f["step"] for f in frames])
    tau = time * parameters["alpha"]
    if (
        len(tau) < 2
        or tau[0] != 0
        or not np.all(np.diff(tau) > 0)
        or not np.allclose(time, steps * parameters["dt"], rtol=0, atol=1e-10)
        or not np.isclose(tau[-1], parameters["horizon"], rtol=0, atol=1e-10)
    ):
        raise ValueError("incomplete or inconsistent grid audit time series")
    return tau


def _finite(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _comparison_rows(micro, pairs, plan, protocol, fields):
    task = micro[0]["task"]
    params = task["parameters"]
    common = plan["comparison_bins"]
    confidence = protocol["confidence_level"]
    weights = bootstrap_weights(len(micro), protocol)
    paths = [record["result"]["frames"] for record in micro]
    time = _time(paths[0], params)
    if any(not np.array_equal(_time(path, params), time) for path in paths[1:]):
        raise ValueError("microscopic process time grids differ")
    masses = np.stack([project_node_mass(path[-1]["rho"], params["bins"], common) for path in paths])
    means = masses.mean(axis=0)
    energies = {
        channel: np.array([[f["exact_" + channel + "_energy"] for f in path] for path in paths], float)
        for channel in ("node", "edge")
    }
    clocks, _ = clock_statistics(time, energies["node"], energies["edge"], weights, confidence=confidence)
    metadata = {
        "epsilon": params["epsilon"],
        "initial": task["initial"],
        "initial_seed": task["initial_seed"],
        "initial_hash": micro[0]["result"]["initial_hash"],
        "processes": len(micro),
        "process_seeds": ",".join(str(r["task"]["process_seed"]) for r in micro),
        "tau": float(time[-1]),
        "comparison_bins": common,
        "reference_bins": plan["reference_bins"],
        "micro_bins": params["bins"],
        "bootstrap_seed": protocol["bootstrap_seed"],
        "bootstrap_samples": len(weights),
        "confidence_level": confidence,
        "uncertainty": "conditional whole-process bootstrap at fixed physical initial state",
        "relaxation_reference": "own finite-window tail median",
        **{
            k: params[k]
            for k in (
                "dynamics",
                "recommender",
                "alpha",
                "ratio",
                "population",
                "quadrature",
                "opinion_method",
                "moving_representation_version",
                "opinion_tolerance",
            )
        },
    }
    for record in pairs:
        bins = record["task"]["parameters"]["bins"]
        frames = record["result"]["pair"]["frames"]
        pair_time = _time(frames, params)
        # Native moving-support rho indexes atoms and must never be interpreted as a histogram.
        if "projected_rho" not in frames[-1]:
            raise ValueError("moving prediction requires an explicit endpoint projection")
        predicted = project_node_mass(frames[-1]["projected_rho"], bins, common)
        row = {
            **metadata,
            "bins": bins,
            "prediction_id": record["task"]["id"],
            **conditional_w1_statistics(masses, predicted, weights, confidence=confidence),
        }
        for channel, matrix in energies.items():
            prediction = np.array([f[channel + "_energy"] for f in frames])
            gap, _ = conditional_energy_gap_statistics(
                time,
                matrix,
                pair_time,
                prediction,
                weights,
                confidence=confidence,
                window_policy="common_observed",
                horizon=float(time[-1]),
            )
            if gap["coverage_status"] != "complete":
                raise ValueError("prediction does not cover the complete microscopic time window")
            clock = release_clock(pair_time, prediction)
            row.update(
                {
                    "d_" + channel: _finite(gap["relative_mean_absolute_gap"]),
                    "d_" + channel + "_lower": _finite(gap["lower"]),
                    "d_" + channel + "_upper": _finite(gap["upper"]),
                    "d_" + channel + "_valid_fraction": gap["valid_fraction"],
                    "d_" + channel + "_status": gap["normalization_status"],
                    "integrated_absolute_gap_" + channel: gap["integrated_absolute_gap"],
                    "micro_initial_energy_" + channel: gap["reference_initial_energy"],
                    "relaxation_" + channel: _finite(clock.area),
                    "relaxation_" + channel + "_status": clock.status,
                    "micro_relaxation_" + channel: _finite(clocks[channel + "_mean"]),
                    "micro_relaxation_" + channel + "_status": clocks[channel + "_status"],
                    **{
                        "micro_relaxation_" + channel + suffix: _finite(clocks[channel + suffix])
                        for suffix in ("_lower", "_upper", "_valid_fraction")
                    },
                }
            )
        if fields is not None:
            fields.extend(
                {
                    "epsilon": params["epsilon"],
                    "initial": task["initial"],
                    "bins": bins,
                    "bin": i,
                    "x": -1 + (i + 0.5) * (2 / common),
                    "micro_mean_mass": float(means[i]),
                    "map_mass": float(predicted[i]),
                }
                for i in range(common)
            )
        yield row


def analysis_rows(plan, records, *, fields=None):
    """Build one row per (epsilon, initial state, prediction mesh) from complete records.

    W1 is in opinion units. D values are dimensionless fractions normalized by
    observed time times the initial conditional microscopic energy. Relaxation
    times use scaled time and an estimated finite-window endpoint for each curve.
    """
    protocol = {**PROTOCOL, **plan.get("analysis_protocol", {})}
    projections: list[dict] | None = [] if fields is not None else None
    rows = [
        row
        for micro, pairs in _cohorts(plan, records)
        for row in _comparison_rows(micro, pairs, plan, protocol, projections)
    ]
    if fields is not None:
        fields.extend(projections)
    return rows
