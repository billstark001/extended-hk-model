"""Study-owned statistics and display data derived from portable observations."""

import csv
import itertools
from collections import defaultdict
from contextlib import ExitStack

import numpy as np

from common.statistics import bootstrap_weights
from theory.variation import with_loio

from common.io.tables import csv_stream


def method_metadata(parameters):
    """Use the same table columns when legacy and moving cohorts coexist."""
    return {
        **parameters,
        "opinion_method": parameters.get("opinion_method", "measure"),
        **{
            name: parameters.get(name, "")
            for name in (
                "moving_representation_version", "moving_supports_per_bin",
                "moving_hk_closure", "moving_structure_mode",
            )
        },
    }


def record_metadata(task):
    return method_metadata({
        **task["parameters"],
        **({"producer_cohort": task["analysis_cohort"], "micro_producer": task.get("micro_producer", ""),
            "pair_producer": task.get("pair_producer", "")} if "analysis_cohort" in task else {}),
    })


def comparison_fields(frame, bins):
    """Return the declared B-cell observation, never infer a grid from atoms."""
    moving = np.asarray(frame.get("positions", [])).size > 0
    names = ("projected_rho", "projected_edge") if moving else ("rho", "edge")
    if any(name not in frame for name in names):
        raise ValueError("moving fields require an explicit read-only comparison projection")
    rho, edge = (np.asarray(frame[name], dtype=float) for name in names)
    if rho.shape != (bins,) or edge.size != bins**2:
        raise ValueError("comparison fields disagree with the declared physical bins")
    return rho, edge.reshape(bins, bins)


def actual_fields(frame, bins):
    """Return actual support for nonlinear node/edge observables."""
    positions = np.asarray(frame.get("positions", []), dtype=float)
    if positions.size:
        rho = np.asarray(frame["rho"], dtype=float)
        edge = np.asarray(frame["edge"], dtype=float)
        if positions.ndim != 1 or rho.shape != positions.shape or edge.size != positions.size**2:
            raise ValueError("native moving positions, masses and edge indices disagree")
        return positions, rho, edge.reshape(positions.size, positions.size)
    rho, edge = comparison_fields(frame, bins)
    return -1 + (np.arange(bins) + 0.5) * (2 / bins), rho, edge


def independent_observations(bundle, tasks, tables):
    """Keep useful scalar evidence when either half of a matched study is absent."""
    for task in tasks:
        is_pair = task["kind"] == "pair"
        record = bundle.prediction(task, fields=False) if is_pair else bundle.record(task, fields=False)
        result = record["result"]
        frames = result["pair"]["frames"] if is_pair else result["frames"]
        prefix = "" if is_pair else "exact_"
        kind = "pair" if is_pair else "micro"
        p = task["parameters"]
        md = {
            **method_metadata(p), "id": task["id"], "initial": task["initial"],
            "initial_hash": result["initial_hash"], "initial_seed": task["initial_seed"],
            "process_seed": "" if is_pair else task["process_seed"],
            "producer_cohort": task.get("analysis_cohort", ""),
            "micro_producer": task.get("micro_producer", ""), "pair_producer": task.get("pair_producer", ""),
        }
        for frame in frames:
            tables.add(kind + "_energy", {
                **md, "step": frame["step"], "tau": frame["time"] * p["alpha"],
                **{name + "_energy": frame[prefix + name + "_energy"] for name in ("node", "edge")},
            })
        final = frames[-1]
        tables.add(kind + "_summary", {
            **md, "observed_horizon_tau": final["time"] * p["alpha"],
            **{name: final.get(prefix + name, "") for name in ("variance", "discordant", "node_energy", "edge_energy")},
        })


class Tables:
    def __init__(self, root):
        from common.experiments.artifacts import ArtifactStage

        self.stage = root if isinstance(root, ArtifactStage) else None
        self.root, self.stack, self.writers = root, ExitStack(), {}

    def __enter__(self):
        return self

    def add(self, name, row):
        if self.stage is not None:
            self.stage.add(name, row)
            return
        if name not in self.writers:
            suffix = ".csv.gz" if name in {"representative_edges", "representative_native_edges"} else ".csv"
            path = self.root / (name + suffix)
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = self.stack.enter_context(csv_stream(path, "wt"))
            writer = csv.DictWriter(handle, list(row))
            writer.writeheader()
            self.writers[name] = writer
        self.writers[name].writerow(row)

    def __exit__(self, *args):
        if self.stage is not None:
            if args[0] is None:
                self.stage.flush()
            return
        self.stack.close()


def matched_bands(records, protocol, tables):
    groups = defaultdict(list)
    for record in records:
        t = record["task"]
        if "matched" in t["roles"]:
            groups[(tuple(t["parameters"].items()), t.get("analysis_cohort", ""), t["initial"])].append(record)
    for members in groups.values():
        members.sort(key=lambda r: r["task"]["branch"])
        t, first = members[0]["task"], members[0]["result"]
        p = record_metadata(t)
        tau = np.array([f["time"] for f in first["frames"]]) * p["alpha"]
        pt = np.array([f["time"] for f in first["pair"]["frames"]]) * p["alpha"]
        for record in members:
            if not np.array_equal(tau, np.array([f["time"] for f in record["result"]["frames"]]) * p["alpha"]):
                raise ValueError("matched cohort time grids differ")
        weights = bootstrap_weights(len(members), protocol)
        quantile = (1 - protocol["confidence_level"]) / 2
        for channel in ("node", "edge"):
            values = np.array([[f["exact_" + channel + "_energy"] for f in r["result"]["frames"]] for r in members])
            low, high = np.quantile(weights @ values, [quantile, 1 - quantile], axis=0)
            pair = np.interp(tau, pt, [f[channel + "_energy"] for f in first["pair"]["frames"]])
            for i, at in enumerate(tau):
                tables.add(
                    "matched_curves",
                    {
                        **p,
                        "initial": t["initial"],
                        "processes": len(members),
                        "channel": channel,
                        "tau": float(at),
                        "mean": float(values[:, i].mean()),
                        "lower": float(low[i]),
                        "upper": float(high[i]),
                        "pair": float(pair[i]),
                        "confidence_level": protocol["confidence_level"],
                        "uncertainty": "conditional process bootstrap",
                    },
                )


def representative_fields(records, protocol, tables):
    groups = defaultdict(list)
    for record in records:
        t, p = record["task"], record["task"]["parameters"]
        if (
            ("population" in t["roles"] or "network_snapshot" in t["roles"])
            and p["dynamics"] == "hk"
            and p["recommender"] == "opinion_random"
            and p["steepness"] == 4
            and p["population"] == protocol["matched_population"]
            and t["initial"] == 0
        ):
            groups[(tuple(p.items()), t.get("analysis_cohort", ""))].append(record)
    for members in groups.values():
        p = record_metadata(members[0]["task"])
        at = protocol["main_snapshot_tau"]

        def snapshot(frames):
            hits = [f for f in frames if np.asarray(f.get("edge", [])).size and np.isclose(f["time"] * p["alpha"], at)]
            if not hits:
                raise ValueError(f"representative snapshot tau={at} was not recorded")
            return hits[0]

        # The same conditional population ensemble supplies the four release curves.
        # Normalize the mean raw energy, rather than averaging normalized branches.
        first = members[0]["result"]
        tau = np.array([f["time"] for f in first["frames"]]) * p["alpha"]
        pair_tau = np.array([f["time"] for f in first["pair"]["frames"]]) * p["alpha"]
        for channel in ("node", "edge"):
            values = np.array([[f["exact_" + channel + "_energy"] for f in r["result"]["frames"]] for r in members])
            for source, times, energy in (
                ("micro", tau, values.mean(0)),
                ("pair", pair_tau, np.array([f[channel + "_energy"] for f in first["pair"]["frames"]])),
            ):
                reference = float(np.median(energy[times >= 0.9 * times[-1]]))
                amplitude = float(energy[0] - reference)
                if amplitude <= 0:
                    raise ValueError("representative release requires positive amplitude")
                for time, raw in zip(times, energy):
                    tables.add(
                        "representative_response",
                        {
                            "epsilon": p["epsilon"],
                            "opinion_method": p.get("opinion_method", "measure"),
                            "source": source,
                            "channel": channel,
                            "tau": float(time),
                            "energy": float(raw),
                            "reference": reference,
                            "remaining": float((raw - reference) / amplitude),
                            "population": p["population"],
                            "initial": 0,
                            "processes": len(members),
                            "horizon_tau": float(times[-1]),
                        },
                    )
        fs = [snapshot(r["result"]["frames"]) for r in members]
        pair = snapshot(members[0]["result"]["pair"]["frames"])
        bins = p["bins"]
        dx = 2 / bins
        axis = -1 + (np.arange(bins) + 0.5) * dx
        micro_fields = [comparison_fields(frame, bins) for frame in fs]
        pair_rho, pair_edge = comparison_fields(pair, bins)
        for source, rho, edge in (
            (
                "micro",
                np.mean([field[0] for field in micro_fields], axis=0),
                np.mean([field[1] for field in micro_fields], axis=0),
            ),
            ("pair", pair_rho, pair_edge),
        ):
            rho, edge = rho / rho.sum(), edge / edge.sum()
            md = {
                "epsilon": p["epsilon"],
                "opinion_method": p.get("opinion_method", "measure"),
                "representation": "comparison_cell_mass",
                "source": source,
                "tau": at,
                "population": p["population"],
                "initial": 0,
                "processes": len(members),
                "bins": bins,
            }
            for i, x in enumerate(axis):
                tables.add(
                    "representative_nodes",
                    {**md, "bin": i, "x": float(x), "mass": float(rho[i]), "density": float(rho[i] / dx)},
                )
                for j, y in enumerate(axis):
                    tables.add(
                        "representative_edges",
                        {
                            **md,
                            "i": i,
                            "j": j,
                            "x": float(x),
                            "y": float(y),
                            "mass": float(edge[i, j]),
                            "density": float(edge[i, j] / dx**2),
                        },
                    )
        if np.asarray(pair.get("positions", [])).size:
            positions, rho, edge = actual_fields(pair, bins)
            md = {
                "epsilon": p["epsilon"], "opinion_method": p.get("opinion_method", "measure"),
                "source": "pair", "tau": at, "population": p["population"],
                "initial": 0, "processes": len(members), "physical_bins": bins,
                "representation": "actual_atoms",
            }
            for i, x in enumerate(positions):
                tables.add("representative_native_nodes", {**md, "support": i, "x": float(x), "mass": float(rho[i])})
                for j, y in enumerate(positions):
                    tables.add(
                        "representative_native_edges",
                        {**md, "i": i, "j": j, "x": float(x), "y": float(y), "mass": float(edge[i, j])},
                    )


def population_variation(records, tables):
    groups = defaultdict(list)
    for record in records:
        t = record["task"]
        if "population" in t["roles"]:
            groups[(tuple(t["parameters"].items()), t.get("analysis_cohort", ""))].append(record)
    for members in groups.values():
        p = record_metadata(members[0]["task"])
        initials = sorted({r["task"]["initial"] for r in members})
        cohorts = [
            sorted([r for r in members if r["task"]["initial"] == g], key=lambda r: r["task"]["branch"])
            for g in initials
        ]
        if len(initials) < 2 or min(map(len, cohorts)) < 2 or len(set(map(len, cohorts))) != 1:
            continue
        times = None
        frames, predictions = [], []
        for cohort in cohorts:
            group = []
            for r in cohort:
                values = {
                    round(f["time"] * p["alpha"], 10): f
                    for f in r["result"]["frames"]
                    if np.asarray(f.get("edge", [])).size
                }
                if times is None:
                    times = sorted(values)
                if sorted(values) != times:
                    raise ValueError("population field snapshot grids differ")
                group.append(values)
            frames.append(group)
            predictions.append(
                {
                    round(f["time"] * p["alpha"], 10): f
                    for f in cohort[0]["result"]["pair"]["frames"]
                    if np.asarray(f.get("edge", [])).size
                }
            )
        draws = np.array(list(itertools.product(range(len(cohorts)), repeat=len(cohorts))))
        assert times is not None
        for at in times:
            yfields, pfields = [], []
            yscalars, pscalars = [], []
            for g, cohort in enumerate(cohorts):
                pf = predictions[g][at]
                bins = p["bins"]
                prho, pe = comparison_fields(pf, bins)
                prho = prho / prho.sum()
                dx = 2 / bins
                pe = pe / pe.sum()

                def excess(frame):
                    x, _, e = actual_fields(frame, bins)
                    e = e / e.sum()
                    mask = np.abs(x[:, None] - x[None, :]) <= p["epsilon"]
                    return float(np.sum((e - np.outer(e.sum(1), e.sum(0))) * mask))

                pfields.append((np.cumsum(prho), np.cumsum(np.cumsum(pe, axis=0), axis=1).ravel()))
                pscalars.append((pf["variance"], excess(pf)))
                yf, ys = [], []
                for b, r in enumerate(cohort):
                    f = frames[g][b][at]
                    rho, edge = comparison_fields(f, bins)
                    rho = rho / rho.sum()
                    edge = edge / edge.sum()
                    yf.append((np.cumsum(rho), np.cumsum(np.cumsum(edge, axis=0), axis=1).ravel()))
                    ys.append((f["exact_variance"], excess(f)))
                    tables.add(
                        "population_outcomes",
                        {
                            **p,
                            "tau": at,
                            "initial": initials[g],
                            "branch": r["task"]["branch"],
                            "variance": f["exact_variance"],
                            "near_consensus_1e8": f["exact_variance"] < 1e-8,
                            "near_consensus_1e6": f["exact_variance"] < 1e-6,
                            "near_consensus_1e4": f["exact_variance"] < 1e-4,
                        },
                    )
                yfields.append(yf)
                yscalars.append(ys)
            for i, metric in enumerate(("node_cdf", "edge_cdf")):
                y = np.array([[v[i] for v in group] for group in yfields])
                prediction = np.array([v[i] for v in pfields])
                stat = with_loio(y, prediction, dx if i == 0 else dx**2)
                if not np.isclose(
                    stat["individual_mse"],
                    stat["process_variance"] + stat["conditional_bias_squared_corrected"],
                    atol=1e-12,
                    rtol=1e-10,
                ):
                    raise ValueError("MSE != W+B²")
                tables.add(
                    "population_variation",
                    {
                        **p,
                        "tau": at,
                        "metric": metric,
                        "initials": len(cohorts),
                        "processes_per_initial": len(cohorts[0]),
                        **stat,
                        "uncertainty": "LOIO range; not a confidence interval",
                    },
                )
            scalar_values = np.array(yscalars)
            ps = np.array(pscalars)
            for i, metric in enumerate(("opinion_variance", "excess_concordance")):
                means = scalar_values[:, :, i].mean(1)
                estimates = means[draws].mean(1)
                low, high = np.quantile(estimates, [0.025, 0.975])
                tables.add(
                    "population_structure",
                    {
                        **p,
                        "tau": at,
                        "metric": metric,
                        "mean": float(means.mean()),
                        "lower": float(low),
                        "upper": float(high),
                        "initials": len(cohorts),
                        "processes_per_initial": len(cohorts[0]),
                        "uncertainty": "exploratory 95% whole-initial-group bootstrap",
                        **with_loio(scalar_values[:, :, i : i + 1], ps[:, i : i + 1]),
                    },
                )


def micro_variation_components(values, weight=1.0):
    """Within-state W and corrected between-state I, without a prediction."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 3 or min(values.shape[:2]) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("micro population variation needs balanced finite initial/process observations")
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError("micro population norm weight must be positive")

    def components(y):
        count, repeats = y.shape[:2]
        means = y.mean(1)
        within = weight * np.sum((y - means[:, None]) ** 2) / (count * (repeats - 1))
        initial = weight * np.sum((means - means.mean(0)) ** 2) / (count - 1) - within / repeats
        return {"process_variance": float(within), "initial_variance_corrected": float(initial)}

    result = components(values)
    alternatives = [components(np.delete(values, g, axis=0)) for g in range(len(values))] if len(values) >= 3 else []
    for key in tuple(result):
        result[key + "_loio_min"] = min(row[key] for row in alternatives) if alternatives else np.nan
        result[key + "_loio_max"] = max(row[key] for row in alternatives) if alternatives else np.nan
    return result


def micro_population_observations(records, tables, *, expected_tasks=()):
    """Describe recorded snapshots and own-terminal states without paired data.

    Terminal ensembles compare each process at its actual recorded endpoint.
    A fixed-step ensemble is calculated only when every planned process has an
    observation at that exact step; an early halt never supplies later fields.
    """
    groups = defaultdict(list)
    for record in records:
        task = record["task"]
        if "population" in task["roles"]:
            groups[(tuple(record_metadata(task).items()), str(task.get("micro_stopping", {})))].append(record)
    for members in groups.values():
        task = members[0]["task"]
        p = record_metadata(task)
        bins, alpha = p["bins"], p["alpha"]
        matching = [t for t in expected_tasks if t["kind"] == "micro" and "population" in t["roles"]
                    and t["parameters"] == task["parameters"]]
        expected = {(t["initial_seed"], t["process_seed"]) for t in matching or [r["task"] for r in members]}
        identities = [(r["task"]["initial_seed"], r["task"]["process_seed"]) for r in members]
        if len(set(identities)) != len(identities):
            raise ValueError("a micro population cohort repeats the same initial/process identity")
        if not set(identities).issubset(expected):
            raise ValueError("observed micro population processes disagree with their selected design")
        initial_hashes = defaultdict(set)
        for record in members:
            initial_hashes[record["task"]["initial_seed"]].add(record["result"]["initial_hash"])
        if any(len(values) != 1 for values in initial_hashes.values()):
            raise ValueError("micro population processes disagree on their complete initial state")
        frames = []
        for record in members:
            values = record["result"]["frames"]
            if not values or any(b["step"] <= a["step"] for a, b in zip(values, values[1:])):
                raise ValueError("micro population observation steps must increase")
            frames.append({int(f["step"]): f for f in values if np.asarray(f.get("edge", [])).size})
        maximum_step = int(np.ceil(p["horizon"] / (alpha * p["dt"]) - 1e-12))
        planned_steps = {0, 1, maximum_step}
        planned_steps.update(min(maximum_step, int(round(at / (alpha * p["dt"])))) for r in members
                             for at in r["task"].get("request_options", {}).get("snapshot_taus", ()))
        endpoints = [int(r["result"]["frames"][-1]["step"]) for r in members]
        selections: list[tuple[str, int | None, list]] = [
            ("terminal", None, [f.get(step) for f, step in zip(frames, endpoints)])
        ]
        selections.extend(("snapshot", step, [f.get(step) for f in frames]) for step in sorted(planned_steps))
        for observation, step, selected in selections:
            available = [(r, f) for r, f in zip(members, selected) if f is not None]
            covered = {r["task"]["initial_seed"] for r, _ in available}
            repeats = [{r["task"]["process_seed"] for r, _ in available if r["task"]["initial_seed"] == g}
                       for g in sorted(covered)]
            full = len(available) == len(expected)
            balanced = len(repeats) >= 2 and len({len(r) for r in repeats}) == 1 and min(map(len, repeats), default=0) >= 2
            common = {
                **p, "observation": observation, "step": step if step is not None else "",
                "tau": step * alpha if step is not None else "", "expected_paths": len(expected),
                "observed_paths": len(available), "initials": len(covered),
                "processes_per_initial": len(repeats[0]) if repeats and len({len(r) for r in repeats}) == 1 else "",
                "minimum_step": min((f["step"] for _, f in available), default=""),
                "maximum_step": max((f["step"] for _, f in available), default=""),
                "complete": full, "status": "complete" if full and balanced else "unbalanced" if full else "missing_observations",
            }
            tables.add("micro_population_coverage", common)
            yfields, yscalars = defaultdict(list), defaultdict(list)
            for initial in sorted(covered):
                yf, ys = [], []
                cohort = sorted([(r, f) for r, f in available if r["task"]["initial_seed"] == initial],
                                key=lambda value: value[0]["task"]["process_seed"])
                for record, frame in cohort:
                    rho, edge = comparison_fields(frame, bins)
                    rho, edge = rho / rho.sum(), edge / edge.sum()
                    x, _, actual_edge = actual_fields(frame, bins)
                    actual_edge = actual_edge / actual_edge.sum()
                    mask = np.abs(x[:, None] - x[None, :]) <= p["epsilon"]
                    excess = float(np.sum((actual_edge - np.outer(actual_edge.sum(1), actual_edge.sum(0))) * mask))
                    variance = frame["exact_variance"]
                    yf.append((np.cumsum(rho), np.cumsum(np.cumsum(edge, axis=0), axis=1).ravel()))
                    ys.append((variance, excess))
                    stopping = record["result"].get("stopping", {})
                    rt = record["task"]
                    tables.add("micro_population_outcomes", {
                        **p, "observation": observation, "initial": rt["initial"], "branch": rt["branch"],
                        "id": rt["id"], "initial_hash": record["result"]["initial_hash"],
                        "initial_seed": rt["initial_seed"], "process_seed": rt["process_seed"],
                        "step": frame["step"], "tau": frame["time"] * alpha,
                        "stop_reason": stopping.get("stop_reason", "unknown"),
                        "stopping_mode": stopping.get("mode", "unknown"),
                        "executed_steps": stopping.get("executed_steps", record["result"]["frames"][-1]["step"]),
                        "max_steps": stopping.get("max_steps", maximum_step),
                        "stable_steps": stopping.get("stable_steps", ""),
                        "variance": variance, "excess_concordance": excess,
                        "node_energy": frame["exact_node_energy"], "edge_energy": frame["exact_edge_energy"],
                        "discordant": frame.get("exact_discordant", ""),
                        "near_consensus_1e8": variance < 1e-8, "near_consensus_1e6": variance < 1e-6,
                        "near_consensus_1e4": variance < 1e-4,
                    })
                yfields[initial] = yf
                yscalars[initial] = ys
            if not full or not balanced:
                continue
            scalars = np.asarray(list(yscalars.values()))
            draws = np.array(list(itertools.product(range(len(scalars)), repeat=len(scalars))))
            for index, metric in enumerate(("opinion_variance", "excess_concordance")):
                group_means = scalars[:, :, index].mean(1)
                lower, upper = np.quantile(group_means[draws].mean(1), [.025, .975])
                tables.add("micro_population_structure", {
                    **common, "metric": metric, "mean": float(group_means.mean()),
                    "lower": float(lower), "upper": float(upper),
                    "uncertainty": "exploratory 95% whole-initial-group bootstrap",
                })
            for index, metric in enumerate(("node_cdf", "edge_cdf")):
                y = np.asarray([[value[index] for value in group] for group in yfields.values()])
                tables.add("micro_population_variation", {
                    **common, "metric": metric, **micro_variation_components(y, (2 / bins) ** (index + 1)),
                    "uncertainty": "LOIO range; not a confidence interval",
                })
