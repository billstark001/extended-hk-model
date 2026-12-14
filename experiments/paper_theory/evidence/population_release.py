"""Processwise structure and finite-window release summaries for pure micro runs.

Each process supplies its actual terminal structure and observed energy window.
No held tail, common-time fiction, conditional selection or prediction enters.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import inspect
import io
import json
from math import log, sqrt
from pathlib import Path
import platform
import subprocess

import numpy as np

from common.io.json import atomic_json, sha
from theory.release import release_clock
from theory.release.ensemble import plateau_check
from theory.runtime.completed import micro_endpoint

from .bundle import Bundle
from .observations import actual_fields
from .population_micro import KERNEL_INDICES, POPULATIONS
from .protocol import KERNELS

METRICS = ("opinion_variance", "excess_concordance", "theta_node", "theta_edge", "delta")
CONFIRMED = {"theta_node": "node_plateau_confirmed", "theta_edge": "edge_plateau_confirmed",
             "delta": "plateau_pair_confirmed"}
PROCESS_TABLE = "population_release_processes"
GROUP_TABLE = "population_release_groups"
SUMMARY_TABLE = "population_release_summary"


def analysis_tables(records, metadata):
    """Persist own-window releases during analysis, before publication plotting.

    A block is one complete physical configuration and producer cohort. The
    public layout combines these authenticated blocks only after selection.
    """
    ordered = sorted(records, key=lambda record: (record["task"]["initial"], record["task"]["branch"]))
    rows = [process_observation(record["task"], record["result"]) for record in ordered]
    groups, summary = summaries(rows)
    settings = {**metadata, "window_policy": "own_observed", "structure_observation": "own_terminal",
                "maximum_tau": metadata["horizon"]}
    return {name: [{**settings, **row} for row in values] for name, values in (
        (PROCESS_TABLE, rows), (GROUP_TABLE, groups), (SUMMARY_TABLE, summary))}


def tail_count(count):
    """The public release clock's guarded, sample-count tail convention."""
    return min(count, min(501, max(51, count // 10)), max(1, count // 5))


def excess_concordance(frame, bins, epsilon):
    """Compare the edge distribution to its actual source/target marginals."""
    positions, _, edge = actual_fields(frame, bins)
    if not np.isfinite(edge).all() or np.any(edge < 0) or edge.sum() <= 0:
        raise ValueError("terminal edge masses must be finite, nonnegative and nonempty")
    edge = edge / edge.sum()
    independent = np.outer(edge.sum(1), edge.sum(0))
    mask = np.abs(positions[:, None] - positions[None, :]) <= epsilon
    return float(np.sum((edge - independent) * mask))


def process_observation(task, result):
    """Calculate all five observables before any process or initial averaging."""
    p = task["parameters"]
    frames = result["frames"]
    micro_endpoint(task, result)
    tau = np.asarray([frame["time"] for frame in frames], dtype=float) * p["alpha"]
    final = frames[-1]
    variance = float(final["exact_variance"])
    if not np.isfinite(variance) or variance < 0:
        raise ValueError("continuous terminal opinion variance is invalid")
    if "microscopic_opinions" in final:
        measured = float(np.var(np.asarray(final["microscopic_opinions"], dtype=float)))
        if not np.isclose(variance, measured, rtol=1e-10, atol=1e-13):
            raise ValueError("terminal variance disagrees with continuous opinions")
    row = dict(rule=p["dynamics"], recommender=p["recommender"], steepness=p["steepness"],
               population=p["population"], initial=task["initial"], branch=task["branch"],
               process_id=task["id"], initial_hash=result["initial_hash"],
               initial_seed=task["initial_seed"], process_seed=task["process_seed"],
               opinion_variance=variance,
               excess_concordance=excess_concordance(final, p["bins"], p["epsilon"]),
               observation_step=int(final["step"]), observation_tau=float(tau[-1]),
               record_count=len(tau), stop_reason=result["stopping"]["stop_reason"],
               stable_steps=result["stopping"]["stable_steps"],
               maximum_steps=result["stopping"]["max_steps"],
               reaches_tau120=bool(tau[-1] >= 120),
               tail_samples=tail_count(len(tau)), tail_start_tau=float(tau[-tail_count(len(tau))]),
               tail_end_tau=float(tau[-1]), plateau_check_window_tau=20.,
               plateau_check_minimum_horizon_tau=120., plateau_check_relative_tolerance=1e-4)
    for channel in ("node", "edge"):
        energy = np.asarray([frame[f"exact_{channel}_energy"] for frame in frames], dtype=float)
        clock = release_clock(tau, energy)
        if clock.plateau != float(np.median(energy[-row["tail_samples"]:])):
            raise ValueError("public guarded tail reference changed")
        if not np.isfinite(clock.area) or clock.area <= 0:
            raise ValueError(f"{task['id']}: nonpositive/undefined {channel} area; no process can be silently omitted")
        row[f"theta_{channel}"] = float(clock.area)
        row[f"{channel}_plateau_confirmed"] = bool(plateau_check(tau, energy))
        row[f"{channel}_tail_reference"] = float(clock.plateau)
        row[f"{channel}_amplitude"] = float(clock.amplitude)
        row[f"{channel}_initial_energy"] = float(energy[0])
        row[f"{channel}_terminal_energy"] = float(energy[-1])
        row[f"{channel}_clock_status"] = clock.status
        row[f"{channel}_negative_area"] = float(clock.negative_area)
        row[f"{channel}_rebound"] = float(clock.rebound)
    row["delta"] = log(row["theta_edge"] / row["theta_node"])
    row["plateau_pair_confirmed"] = row["node_plateau_confirmed"] and row["edge_plateau_confirmed"]
    return row


def summaries(rows):
    """Equal initial-state weights and one SEM, retaining every process."""
    configurations = defaultdict(list)
    for row in rows:
        configurations[(row["rule"], row["recommender"], row["population"])].append(row)
    groups, output = [], []
    for (rule, rec, n), members in sorted(configurations.items()):
        identities = {(r["initial"], r["branch"]) for r in members}
        if len(members) != 16 or identities != {(g, b) for g in range(4) for b in range(4)}:
            raise ValueError("every configuration requires all four initial states and four processes")
        for g in range(4):
            cohort = [r for r in members if r["initial"] == g]
            if len({r["initial_hash"] for r in cohort}) != 1 or len({r["process_seed"] for r in cohort}) != 4:
                raise ValueError("initial/process identities are inconsistent")
        for metric in METRICS:
            entries = []
            for g in range(4):
                cohort = [r for r in members if r["initial"] == g]
                values = np.asarray([r[metric] for r in cohort], dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError("all process observables must be finite; no process may be filtered")
                flag = CONFIRMED.get(metric)
                entry = dict(metric=metric, rule=rule, recommender=rec, population=n, initial=g,
                             group_index=g, value=float(values.mean()), processes_per_initial=4,
                             initial_hash=cohort[0]["initial_hash"],
                             confirmed_count=sum(bool(r[flag]) for r in cohort) if flag else "",
                             confirmed_total=4 if flag else "",
                             minimum_observed_tau=min(r["observation_tau"] for r in cohort),
                             maximum_observed_tau=max(r["observation_tau"] for r in cohort))
                entries.append(entry)
                groups.append(entry)
            values = np.asarray([r["value"] for r in entries])
            output.append(dict(metric=metric, rule=rule, recommender=rec, population=n,
                               mean=float(values.mean()), se=float(values.std(ddof=1) / sqrt(4)),
                               n_initial=4, processes_per_initial=4, n_process=16,
                               confirmed_count=sum(r["confirmed_count"] for r in entries) if metric in CONFIRMED else "",
                               confirmed_total=16 if metric in CONFIRMED else "",
                               minimum_observed_tau=min(r["observation_tau"] for r in members),
                               maximum_observed_tau=max(r["observation_tau"] for r in members)))
    return groups, output


def write_csv(path, rows):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if str(path).endswith(".gz"):
        with Path(path).open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as compressed_text:
                    write(compressed_text)
    else:
        with Path(path).open("w", encoding="utf-8", newline="") as stream:
            write(stream)


def capture(source, output, *, epsilon=.4, verify_raw=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError("write the new analysis outside the sealed source bundle")
    model = Path(__file__).resolve().parents[3]
    rows, raw_sources, used = [], [], {}
    with Bundle(source) as bundle:
        tasks = [t for t in bundle.tasks.values() if t["kind"] == "micro"
                 and "population" in t["roles"] and t["parameters"]["epsilon"] == epsilon]
        expected = {(rule, rec, z, n, g, b) for rule in ("hk", "deffuant")
                    for rec, z in (KERNELS[i] for i in KERNEL_INDICES) for n in POPULATIONS
                    for g in range(4) for b in range(4)}
        identities = {(t["parameters"]["dynamics"], t["parameters"]["recommender"],
                       t["parameters"]["steepness"], t["parameters"]["population"], t["initial"], t["branch"]) for t in tasks}
        if len(tasks) != 480 or identities != expected:
            raise ValueError("formal release capture requires the complete three-law/five-N 4x4 micro design")
        provenance = {r["id"]: r for r in bundle.manifest["provenance"] if r["kind"] == "micro"}
        initial_hashes = defaultdict(set)
        for index, task in enumerate(tasks):
            p = task["parameters"]
            if (task.get("execution") != "micro_only" or task.get("micro_stopping") != {"mode": "ehk_natural"}
                    or p["alpha"] != .02 or p["horizon"] != 400 or p["dt"] != 1
                    or p["ratio"] != 2 or p["degree"] != 15 or p["recommendations"] != 10
                    or p["bins"] != 161 or p["opinion_tolerance"] != p["epsilon"]):
                raise ValueError("the source differs from the declared formal pure-micro protocol")
            raw = provenance[task["id"]]
            if verify_raw and sha(Path(raw["path"])) != raw["sha256"]:
                raise ValueError("raw source content differs from the sealed export")
            record = bundle.record({**task, "unpaired": True}, fields=("rho", "edge", "microscopic_opinions"))
            row = process_observation(task, record["result"])
            row.update(raw_source_path=raw["path"], raw_source_sha256=raw["sha256"])
            rows.append(row)
            raw_sources.append(raw)
            initial_hashes[(p["population"], task["initial"])].add(row["initial_hash"])
            if (index + 1) % 80 == 0:
                print(f"Captured {index + 1}/{len(tasks)} formal process observations", flush=True)
        if any(len(values) != 1 for values in initial_hashes.values()):
            raise ValueError("algorithms/rules do not share the declared physical initial states")
        physical_states = {next(iter(values)) for values in initial_hashes.values()}
        if len(physical_states) != 20:
            raise ValueError("the five populations by four initial states must give 20 distinct physical states")
        used = dict(bundle.used)
        plan_identity = bundle.plan["plan_fingerprint"]
    groups, summary = summaries(rows)
    output.mkdir(parents=True, exist_ok=True)
    files = {"process_observables.csv.gz": rows, "groups.csv": groups, "figure5_summary.csv": summary}
    for name, values in files.items():
        write_csv(output / name, values)
    windows = np.asarray([r["observation_tau"] for r in rows])
    counts = dict(Counter(r["stop_reason"] for r in rows))
    protocol = dict(schema=1, layout="microscopic_structure_and_release_2x4", epsilon=epsilon, ratio=2.,
                    structure_observation="own_terminal", window_policy="own_observed",
                    structure_window_description="Each process's actual terminal state, at natural stopping or the 20000-round cap",
                    area_window_description="Each process's complete observed window from zero to its own actual terminal time; no held or extrapolated tail",
                    maximum_tau=400., minimum_observed_tau=float(windows.min()), maximum_observed_tau=float(windows.max()),
                    terminal_tau_quantiles={str(q): float(np.quantile(windows, q)) for q in (0, .25, .5, .75, 1)},
                    process_count=len(rows), configurations=30, initial_state_groups=120,
                    unique_physical_initial_states=len(physical_states), shared_initials_across_rules_and_recommenders=True,
                    population_values=list(POPULATIONS), recommendation_values=[list(KERNELS[i]) for i in KERNEL_INDICES],
                    initials_per_configuration=4, processes_per_initial=4,
                    grouping="per-process observable -> four-process initial mean -> four equally weighted initial means",
                    uncertainty="one SEM: sample standard deviation of four initial-state means / sqrt(4), ddof=1",
                    release_function="theory.release.release_clock(tau, energy)",
                    release_reference="own guarded sample-tail median; no clipping and no extrapolation",
                    tail_guard="min(n,min(501,max(51,n//10)),max(1,n//5))",
                    tail_samples_min=min(r["tail_samples"] for r in rows), tail_samples_max=max(r["tail_samples"] for r in rows),
                    plateau_check=dict(window=20., minimum_horizon=120., tolerance=1e-4),
                    plateau_confirmation_counts={name: sum(bool(r[name]) for r in rows) for name in (*CONFIRMED.values(),)},
                    delta="log(theta_edge/theta_node) computed per process before averaging",
                    stop_reasons=counts, natural_halt_is_not_plateau_confirmation=True,
                    fixed_tau120_actual_coverage=sum(r["reaches_tau120"] for r in rows),
                    all_processes_retained=True, no_held_tails=True, solver_executions=0)
    atomic_json(output / "protocol.json", protocol)
    production_sources = [Path(__file__)]
    for function in (release_clock, plateau_check):
        source_file = inspect.getsourcefile(function)
        if source_file is None:
            raise ValueError("public release function has no inspectable production source")
        production_sources.append(Path(source_file))
    provenance = dict(schema=1, source=str(source), source_plan_fingerprint=plan_identity,
                      source_data_manifest_sha256=sha(source / "data_manifest.json"),
                      source_analysis_manifest_sha256=sha(source / "analysis_manifest.json"),
                      source_observation_documents=used, source_raw=raw_sources,
                      raw_sha256_verified=verify_raw, model_git_head=subprocess.check_output(
                          ["git", "-C", str(model), "rev-parse", "HEAD"], text=True).strip(),
                      production_source_sha256={str(path): sha(path) for path in production_sources},
                      output_sha256={name: sha(output / name) for name in (*files, "protocol.json")},
                      python=platform.python_version(), numpy=np.__version__)
    atomic_json(output / "input_provenance.json", provenance)
    print(json.dumps(dict(state="complete", rows=len(rows), groups=len(groups), summaries=len(summary),
                          terminal_tau_range=[float(windows.min()), float(windows.max())], stop_reasons=counts)))
    return protocol


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epsilon", type=float, default=.4)
    parser.add_argument("--verify-raw", action="store_true")
    args = parser.parse_args(argv)
    return capture(args.source, args.output_dir, epsilon=args.epsilon, verify_raw=args.verify_raw)


if __name__ == "__main__":
    main()
