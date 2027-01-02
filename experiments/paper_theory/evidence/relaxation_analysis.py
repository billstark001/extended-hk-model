"""Conditional comparisons for independent, possibly unequal, observed time windows."""

import inspect
from collections import defaultdict
from pathlib import Path

import numpy as np

from common.io.json import sha
from common.statistics import bootstrap_weights, paired_difference
from theory.energy import interaction_matrix
from theory.energy_statistics import conditional_energy_gap_statistics
from theory.exposure import at_least_one
from theory.recommendation import recommendation_kernel
from theory.relaxation import align, analysis_grid, contrast, cumulative_area, forward_errors
from theory.relaxation.decomposition import full_contrast, summarize_windows
from theory.relaxation.eligibility import same_state
from theory.release.ensemble import plateau_check

from .peak_observations import frame_terminal_peaks
from .solver_observations import PHYSICAL, method_identity

FIELDS = ("rho", "positions", "microscopic_opinions")
CONDITION = tuple(k for k in PHYSICAL if k not in ("recommender", "steepness", "bins", "quadrature", "horizon"))
POOLED = tuple(k for k in CONDITION if k != "dynamics")
POLICIES = {("random", 1): "Random", ("opinion_random", 4): "Opinion4"}
FACTORS = ("log_node", "log_edge", "drop")
FULL_MEANS = (
    *FACTORS,
    "log_replacement",
    "log_post",
    "share",
    "timing_R",
    "timing_M",
    "remainder",
    "ref",
    "d_edge",
    "w_random",
    "w_opinion",
    "gap_random",
    "gap_opinion",
)


def model_name(task):
    mode = task["relaxation"]["eligibility"]
    if mode == "observed":
        return "micro"
    if mode == "finite":
        return "moving" if method_identity(task["parameters"])[0] == "measure_moving" else "fixed"
    return mode


def _estimates(point, samples, protocol):
    row = {k: float(v) for k, v in point.items()}
    for k, sample in samples.items():
        ci = paired_difference(sample, 0, confidence=protocol["confidence_level"])
        row[k + "_lo"], row[k + "_hi"] = ci["lower"], ci["upper"]
        row[k + "_valid"] = int(np.isfinite(sample).sum())
    return row


def _full_comparison(random, opinion):
    return {
        **full_contrast(random, opinion),
        "w_random": random["w"],
        "w_opinion": opinion["w"],
        "gap_random": random["gap"],
        "gap_opinion": opinion["gap"],
    }


def _read(bundle, task, md, protocol, grid, stage):
    """Keep native step accounting and terminal diagnostics separate from held curves."""
    p, config = task["parameters"], protocol["relaxation"]
    micro = task["kind"] == "micro"
    reader = bundle.record if micro else bundle.prediction
    result = reader(task, fields=FIELDS)["result"]
    frames = result["frames"] if micro else result["pair"]["frames"]
    diag = result["stopping"] if micro else result["pair"]["diagnostics"]
    stopped = diag["stop_reason"] == "halt" if micro else diag["converged"]
    prefix = "exact_" if micro else ""
    time, node, edge, rw, motion = (
        np.array([f[key] for f in frames])
        for key in ("time", prefix + "node_energy", prefix + "edge_energy", "budget_rewire", "budget_motion")
    )
    tau = p["alpha"] * time
    k = round(min(p["horizon"], config["cutoff"]) / p["alpha"])
    if len(tau) <= k:
        raise ValueError("loss split requires actual observations over the entire prefix")
    row = {
        **md,
        "id": task["id"],
        "branch": task["branch"],
        "process_seed": task["process_seed"],
        "bins": p["bins"],
        "quadrature": p["quadrature"],
        "observed_tau": tau[-1],
        "maximum_tau": p["horizon"],
        "held_tau": p["horizon"] - tau[-1],
        "stop_reason": diag["stop_reason"],
        "stable_steps": diag.get("stable_steps", 0),
        "budget_residual": np.max(np.abs(edge - edge[0] - rw - motion)),
        **frame_terminal_peaks(frames[-1], p, microscopic=micro),
    }
    for name, values in (("rho", node), ("edge", edge)):
        row[name + "_plateau_confirmed"] = plateau_check(
            tau,
            values,
            window=protocol["plateau_window_tau"],
            minimum_horizon=protocol["minimum_plateau_tau"],
            tolerance=protocol["plateau_relative_tolerance"],
        )
    for name, values in (("R", rw), ("M", motion)):
        loss = -np.diff(values[: k + 1])
        row["native_J_" + name] = loss @ ((tau[1 : k + 1] + tau[:k]) / 2)
        row["variation_" + name] = np.abs(loss).sum()
    stage.add("relaxation_runs", row)
    observed = None
    if micro:
        observed = same_state(p, result["relaxation"])
        observed["realized_loss"] = -np.diff(rw[: k + 1])
        observed["rewires"] = np.diff([f["rewires"] for f in frames[: k + 1]]) / p["population"]
    return align(grid, tau, node, edge, rw, stopped=stopped), observed, tau[-1]


def _eligibility(stage, md, series, members, config, weights, protocol):
    """All windows refer to the old state of each update, including step zero."""
    step = md["alpha"]
    stride = round(config["interval"] / step)
    paths = {name: np.stack([s[name] for s in series]) for name in series[0]}
    means = {name: a.mean(axis=0) for name, a in paths.items()}
    for i in range(0, round(config["short"] / step), stride):
        stage.add(
            "eligibility_curves",
            {**md, "tau": (i + stride / 2) * step, **{k: v[i : i + stride].mean() for k, v in means.items()}},
        )
    bounds = [*config["windows"], config["cutoff"]]
    for start, end in zip(bounds, bounds[1:]):
        window = slice(round(start / step), round(end / step))
        avg = {k: v[:, window].mean(axis=1) for k, v in paths.items()}
        for j, task in enumerate(members):
            stage.add(
                "eligibility_path_windows",
                {
                    **md,
                    "start": start,
                    "end": end,
                    "id": task["id"],
                    "process_seed": task["process_seed"],
                    **{key: value[j] for key, value in avg.items()},
                },
            )
        stage.add(
            "eligibility_windows",
            {
                **md,
                "start": start,
                "end": end,
                **_estimates(
                    {k: v.mean() for k, v in avg.items()},
                    {k: weights @ v for k, v in avg.items()} if weights is not None else {},
                    protocol,
                ),
            },
        )


def _forward(stage, md, tau, curves, weights, protocol, moving_edge):
    """Match deterministic arms to the same draws of the microscopic processes."""
    n = len(tau)
    actual = curves["micro"][:, :, :n]
    finite = None
    draws: dict[str, np.ndarray] = {}
    for model in ("moving", "edge_stock", "receiver"):
        if model not in curves:
            continue
        prediction = curves[model][:, :, :n]
        point, signed = forward_errors(tau, actual, prediction)
        sample = forward_errors(tau, actual, prediction, weights=weights)[0] if weights is not None else {}
        if model == "moving":
            finite, draws = point.copy(), sample.copy()
        elif finite is not None:
            for key in ("rho_D", "edge_D", "loss_D"):
                point["change_" + key] = point[key] - finite[key]
                if sample:
                    sample["change_" + key] = sample[key] - draws[key]
        case = {**md, "model": model}
        # Truncating a nonnegative integral gives a full-window lower bound without a held cap tail.
        point["edge_D_lower_bound"] = point["edge_D"] * tau[-1] / protocol["relaxation"]["horizon"]
        point["moving_edge_D_full"] = moving_edge
        stage.add("forward_errors", {**case, "end": tau[-1], **_estimates(point, sample, protocol)})
        for i, t in enumerate(tau):
            stage.add("forward_curves", {**case, "tau": t, **{k: v[i] for k, v in signed.items()}})


def _condition(bundle, tasks, md, protocol, stage):
    config = protocol["relaxation"]
    grid, short = (analysis_grid(config[k], md["alpha"], config["interval"]) for k in ("horizon", "short"))
    groups = defaultdict(list)
    for task in tasks:
        p = task["parameters"]
        groups[POLICIES[p["recommender"], p["steepness"]], model_name(task)].append(task)
    points, samples = {}, {}
    full_points, full_samples = {}, {}
    factor_draws = {}
    seed_sets = set()
    for rec in POLICIES.values():
        curves, sources, endpoints = {}, {}, {}
        weights = None
        for policy, model in sorted(groups):
            if policy != rec:
                continue
            members = sorted(groups[rec, model], key=lambda task: task["branch"])
            present = [t for t in members if t["id"] in bundle.manifest["records"]]
            case = {**md, "rec": rec, "model": model}
            stage.add("relaxation_coverage", {**case, "planned": len(members), "completed": len(present)})
            if model != "micro" and len(members) != 1:
                raise ValueError("ambiguous predictor for a matched condition")
            if model == "micro":
                seeds = tuple(t["process_seed"] for t in members)
                if len(set(seeds)) != len(seeds):
                    raise ValueError("duplicate process seed in matched relaxation")
                seed_sets.add(seeds)
            times = short if model in ("receiver", "edge_stock") else grid
            records = [_read(bundle, task, case, protocol, times, stage) for task in present]
            if len(present) != len(members):
                continue
            sources[model] = present
            curves[model] = np.stack([c for c, _, _ in records])
            endpoints[model] = [t for _, _, t in records]
            if model == "micro":
                if len(records) > 1:
                    weights = bootstrap_weights(
                        len(records), {**protocol, "bootstrap_seed": protocol["bootstrap_seed"] + md["initial"]}
                    )
                _eligibility(stage, case, [v for _, v, _ in records], members, config, weights, protocol)
            if times is grid:
                args = dict(cutoffs=(config["cutoff"], grid[-1]), late=config["late"])
                point, full = summarize_windows(grid, curves[model], **args)
                sample, full_sample = (
                    summarize_windows(grid, curves[model], weights=weights, **args)
                    if model == "micro" and weights is not None
                    else ({}, {})
                )
                points[rec, model], samples[rec, model] = point, sample
                full_points[rec, model], full_samples[rec, model] = full, full_sample
                stage.add(
                    "relaxation_clocks", {**case, "processes": len(records), **_estimates(point, sample, protocol)}
                )
                stage.add(
                    "relaxation_full_clocks",
                    {**case, "processes": len(records), **_estimates(full, full_sample, protocol)},
                )
        if "micro" not in curves:
            continue
        for model, predictions in sources.items():
            if model == "micro":
                continue
            for task in sources["micro"]:
                stage.add(
                    "relaxation_comparisons",
                    {
                        **md,
                        "rec": rec,
                        "model": model,
                        "micro_task_id": task["id"],
                        "process_seed": task["process_seed"],
                        "pair_task_id": predictions[0]["id"],
                    },
                )
        moving_edge = np.nan
        area = cumulative_area(grid, curves["micro"])
        for model in ("fixed", "moving"):
            if model not in curves:
                continue
            error = cumulative_area(grid, curves[model]) - area
            late = int(np.searchsorted(grid, config["late"]))
            reference = curves["micro"]
            for j, key in enumerate(("rho", "edge")):
                # D compares raw energies. The late fraction uses signed, normalized release areas.
                statistic, _ = conditional_energy_gap_statistics(
                    grid,
                    reference[:, j],
                    grid,
                    curves[model][0, j],
                    weights if weights is not None else np.ones((1, 1)),
                    confidence=protocol["confidence_level"],
                )
                total = error[j, -1]
                tail = total - error[j, late]
                if model == "moving" and key == "edge":
                    moving_edge = 100 * statistic["relative_mean_absolute_gap"]
                # The statistic sees aligned data. Real reference coverage ends when the first branch stops.
                raw_end = min(endpoints["micro"])
                predicted_end = endpoints[model][0]
                statistic.update(
                    reference_observed_horizon_tau=raw_end,
                    observed_horizon_tau=predicted_end,
                    reference_held_duration_tau=grid[-1] - raw_end,
                    held_duration_tau=grid[-1] - predicted_end,
                    window_policy="hold_confirmed_stops",
                    observed_coverage_status=("complete" if min(raw_end, predicted_end) >= grid[-1] else "early_stop"),
                )
                stage.add(
                    "relaxation_discrepancies",
                    {
                        **md,
                        "rec": rec,
                        "model": model,
                        "channel": key,
                        **statistic,
                        "area_error": total,
                        "late_area_error": tail,
                        "late_fraction": tail / total if abs(total) > 1e-12 else np.nan,
                    },
                )
            for i, t in enumerate(grid):
                stage.add(
                    "relaxation_area_errors",
                    {**md, "rec": rec, "model": model, "tau": t, "rho_error": error[0, i], "edge_error": error[1, i]},
                )
        _forward(stage, {**md, "rec": rec}, short, curves, weights, protocol, moving_edge)
    if len(seed_sets) > 1:
        raise ValueError("policy contrasts require the same ordered microscopic processes")
    changes = {}
    for model in ("micro", "fixed", "moving"):
        a, b = ("Random", model), ("Opinion4", model)
        if a not in points or b not in points:
            continue
        delta = contrast(points[a], points[b])
        sample = contrast(samples[a], samples[b]) if samples[a] else {}
        full = _full_comparison(full_points[a], full_points[b])
        full_sample = _full_comparison(full_samples[a], full_samples[b]) if full_samples[a] else {}
        if full_sample:
            factor_draws = {key: full_sample[key] for key in FULL_MEANS}
        changes[model] = delta
        stage.add("relaxation_contrasts", {**md, "model": model, **_estimates(delta, sample, protocol)})
        stage.add("relaxation_full_contrasts", {**md, "model": model, **_estimates(full, full_sample, protocol)})
        if model != "micro" and "micro" in changes:
            errors = {key: v - changes["micro"][key] for key, v in delta.items()}
            stage.add("relaxation_errors", {**md, "model": model, **errors})
    stage.put_summary(factor_draws)


def materialize(bundle, cache, code_identity):
    """Cache one paired policy comparison per physical setting and initial state."""
    protocol = bundle.plan["analysis_protocol"]
    blocks = defaultdict(list)
    initial_hashes: dict[tuple, str] = {}
    producers: dict[str, object] = {}
    resolutions: dict[tuple, tuple] = {}
    for task in bundle.tasks.values():
        if "relaxation" not in task:
            continue
        p = task["parameters"]
        # Policy contrasts, rule averages and cap comparisons must never pool
        # different discretizations. The empirical observation grid is independent.
        method = "micro" if task["kind"] == "micro" else method_identity(p)[0]
        scope = tuple(p[k] for k in POOLED) + (method,)
        resolution = (p["bins"],) if method == "micro" else (p["bins"], p["quadrature"], method_identity(p))
        if resolutions.setdefault(scope, resolution) != resolution:
            raise ValueError(f"incompatible {method} grids or closures in matched relaxation")
        block = tuple(p[k] for k in CONDITION) + (task["initial"], task["initial_seed"], task["selection"])
        blocks[block].append(task)
        if task["id"] not in bundle.manifest["records"]:
            continue
        identity = p["population"], task["initial_seed"]
        digest = bundle.manifest["records"][task["id"]]["initial_hash"]
        if initial_hashes.setdefault(identity, digest) != digest:
            raise ValueError("matched relaxation requires the same complete microscopic initial state")
        producer = bundle.manifest.get("record_bindings", {}).get(
            task["id"], bundle.manifest["bindings"].get(task["kind"])
        )
        if producers.setdefault(task["kind"], producer) != producer:
            raise ValueError("analyze different relaxation producers separately")
    if not blocks:
        return [], []
    functions = (
        materialize,
        summarize_windows,
        align,
        same_state,
        at_least_one,
        recommendation_kernel,
        interaction_matrix,
        conditional_energy_gap_statistics,
    )
    sources = [Path(inspect.getfile(f)) for f in functions]
    code = {
        **code_identity((frame_terminal_peaks,)),
        "relaxation": {f.__module__: sha(p) for f, p in zip(functions, sources)},
    }
    parts = []
    for block, tasks in sorted(blocks.items()):
        members = sorted(tasks, key=lambda t: t["id"])
        available = [t for t in members if t["id"] in bundle.manifest["records"]]
        md = dict(zip((*CONDITION, "initial", "initial_seed", "selection"), block))
        md["initial_hash"] = initial_hashes.get((md["population"], md["initial_seed"]), "")
        deps = {
            "tasks": members,
            "files": bundle.dependencies(available, fields=FIELDS),
            "metadata": md,
            "producers": producers,
            "protocol": protocol,
            "code": code,
        }
        parts.append(
            cache.materialize(
                "matched_relaxation", deps, lambda stage: _condition(bundle, members, md, protocol, stage)
            )
        )
    return parts, sources


def _scan(tasks, clocks, md):
    """Only a matching, independently initialized moving scan may supply the uniform reference."""
    params = [
        t["parameters"]
        for t in tasks
        if "relaxation" in t and model_name(t) == "moving" and all(t["parameters"][k] == md[k] for k in CONDITION)
    ]
    if not params:
        return None
    common = set(PHYSICAL) - {"recommender", "steepness", "record_tau"}
    ids = {
        t["id"]
        for t in tasks
        if t["kind"] == "measure"
        and "effects" in t["roles"]
        and not any(k.startswith("initial_") for k in t["request_options"])
        and method_identity(t["parameters"]) == method_identity(params[0])
        and all(t["parameters"][k] == params[0][k] for k in common)
    }
    times = {}
    for row in clocks:
        if row["id"] in ids and row["is_observed_endpoint"]:
            key = row["recommender"], row["steepness"], row["channel"]
            if key in times:
                raise ValueError("ambiguous independent uniform scan")
            times[key] = row["mean_tau"]
    result = {}
    for channel in ("node", "edge"):
        a, b = [times.get((*policy, channel), np.nan) for policy in POLICIES]
        if not (a > 0 and b > 0):
            return None
        result["log_" + channel] = np.log(b / a)
    return result


def aggregate(stage, parts, plan, clocks):
    """Equal weight for each complete initial state, including within each paired draw."""
    if "eligibility_curves" in stage.names():
        _pooled_curves(
            stage,
            "eligibility_curves",
            "eligibility_means",
            ("rec", "tau"),
            ("receiver", "actual", "finite", "edge_stock", "conservative_bound"),
        )
    if "forward_curves" in stage.names():
        _pooled_curves(stage, "forward_curves", "forward_means", ("model", "tau"), ("loss", "edge", "rho"))
        _pooled_curves(
            stage,
            "forward_errors",
            "forward_error_means",
            ("model", "end"),
            ("loss_D", "edge_D", "rho_D", "loss_bias", "edge_bias", "rho_bias"),
        )
    if "relaxation_full_contrasts" not in stage.names():
        return
    groups = defaultdict(list)
    for part in parts:
        if "relaxation_full_contrasts" in part.names():
            samples = part.get_summary()
            for row in part.rows("relaxation_full_contrasts"):
                groups[tuple(row[k] for k in CONDITION), row["model"]].append((row, samples))
    for (condition, model), entries in groups.items():
        md = dict(zip(CONDITION, condition))
        members = {r["initial"] for r, _ in entries}
        if len(members) != len(entries):
            raise ValueError("duplicate initial state in matched relaxation")
        # The two splits share the same release clocks, so the original log
        # factors and their paired intervals are independent of the cutoff.
        keys = FULL_MEANS if model == "micro" else FACTORS
        point = {key: np.mean([r[key] for r, _ in entries]) for key in keys}
        draws = {}
        if model == "micro" and all(sample for _, sample in entries):
            draws = {key: np.mean([sample[key] for _, sample in entries], axis=0) for key in keys}
        estimates = _estimates(point, draws, plan["analysis_protocol"])
        case = {**md, "model": model, "initials": len(members)}
        if model == "micro":
            stage.add("relaxation_full_means", {**case, **estimates})
        factors = {k: v for k, v in estimates.items() if k.startswith(FACTORS)}
        stage.add("relaxation_factors", {**case, **factors})
        if model == "micro" and clocks:
            scan = _scan(plan["tasks"], clocks, md)
            if scan:
                stage.add("relaxation_factors", {**md, "model": "scan", "initials": 1, **scan})


def _pooled_curves(stage, source, destination, keys, fields):
    """Average condition-level values with equal weights, also for rule/initial subsets."""
    indices = (*POOLED, *keys, "dynamics", "initial")
    grouped: dict[tuple, dict] = defaultdict(dict)
    for row in stage.rows(source):
        case = row["dynamics"], row["initial"], row["rec"]
        coord = tuple(row[k] for k in (*POOLED, *keys))
        for rule in (None, row["dynamics"]):
            for initial in (None, row["initial"]):
                cells = grouped[(*coord, rule, initial)]
                if case in cells:
                    raise ValueError("ambiguous cohort in eligibility comparison")
                cells[case] = [row[key] for key in fields]
    for index, cells in grouped.items():
        averages = np.mean(list(cells.values()), axis=0)
        stage.add(destination, {**dict(zip(indices, index)), "conditions": len(cells), **dict(zip(fields, averages))})
