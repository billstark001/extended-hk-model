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
