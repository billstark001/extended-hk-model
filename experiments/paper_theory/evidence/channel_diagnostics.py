"""Source-only fixed/moving finite-step budgets and paired rebound diagnostics.

``plan``/``run`` generate the declared 180 deterministic traces without a paper
checkout or previous dataset. ``analyze`` can instead authenticate two completed
energy-audit runs; their original tasks and producers remain the evidence inputs.
``plot`` reads only the compact, authenticated analysis products.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from common.experiments.plans import freeze_manifest, freeze_plan, read_plan
from common.io.json import atomic_json, fingerprint, sha
from common.io.records import read_record
from common.io.tables import csv_rows, parse_csv_scalar, write_dict_rows
from common.runtime.concurrency import parse_concurrency
from common.runtime.failures import ProtocolError
from common.runtime.process import acquire_lock, release_lock, run_tasks
from theory.parameters import Parameters
from theory.runtime.measure import measure_request

from ..runtime.build import build
from .energy_audit import run_one
from .protocol import KERNELS

METHODS = {"fixed": "measure", "moving": "measure_moving"}
EPSILONS = (.2, .4, .8)
RATIOS = (.25, 2., 10.)
TOLERANCE = 1e-12
SCHEMA = 1


def coordinate(p):
    return tuple(p[name] for name in ("dynamics", "epsilon", "recommender", "steepness", "ratio"))


def design(*, horizon=30., bins=241, working_set_bytes=1 << 30):
    """Declare both representations of the same 90 physical configurations."""
    if (not np.isfinite(horizon) or horizon <= 0
            or not np.isclose(horizon / .02, round(horizon / .02), atol=1e-9, rtol=0)):
        raise ValueError("horizon must be a positive multiple of alpha*dt=.02")
    tasks = []
    for method, rule, epsilon, (recommender, steepness), ratio in product(
        METHODS.values(), ("hk", "deffuant"), EPSILONS, KERNELS, RATIOS,
    ):
        p = Parameters(dynamics=rule, epsilon=epsilon, recommender=recommender, steepness=steepness,
                       ratio=ratio, alpha=.02, dt=1., bins=bins, quadrature=33, population=500,
                       degree=15, recommendations=10, horizon=horizon, record_tau=.02,
                       opinion_tolerance=epsilon, opinion_method=method)
        core = {"kind": "trace", "parameters": asdict(p)}
        identifier = "channel_diagnostics_" + fingerprint(core)[:20]
        request = measure_request(identifier, p, final_state=False,
                                  max_request_working_set_bytes=working_set_bytes)
        for name, value in request["observables"].items():
            if isinstance(value, bool):
                request["observables"][name] = False
        tasks.append({"id": identifier, **core, "payload": {
            "id": identifier, "kind": "trace", "request": request,
            "physical_dt": p.dt, "snapshot_steps": [], "budgets": True,
        }})
    return {
        "schema": SCHEMA, "profile": "channel_diagnostics", "bins": bins,
        "horizon_tau": horizon, "sign_tolerance": TOLERANCE,
        "initialization": "uniform continuous node law and random-mixing edges; represented by each method",
        "sampling": "every physical opportunity, including zero; no early stopping",
        "opinion_tolerance_policy": "R=epsilon", "tasks": tasks,
    }


def trace_statistics(task, result, *, tolerance=TOLERANCE):
    """Separate cumulative budgets, local increments and sustained drawup."""
    p = task["parameters"]
    expected = round(p["horizon"] / (p["alpha"] * p["dt"]))
    frames = result["frames"]
    if [frame["step"] for frame in frames] != list(range(expected + 1)):
        raise ProtocolError("channel diagnostics require every physical opportunity")
    arrays = {name: np.asarray([frame[name] for frame in frames], dtype=float)
              for name in ("edge_energy", "node_energy", "budget_rewire", "budget_motion")}
    if not all(np.isfinite(values).all() for values in arrays.values()):
        raise ProtocolError("nonfinite channel energy or mechanism budget")
    e, r, m = (arrays[name] for name in ("edge_energy", "budget_rewire", "budget_motion"))
    if e[0] <= 0:
        raise ProtocolError("rebound normalization requires positive initial edge energy")
    if abs(r[0]) > tolerance or abs(m[0]) > tolerance:
        raise ProtocolError("cumulative channel budgets must start at zero")
    delta = np.diff(e)
    positive = delta > tolerance
    starts = np.flatnonzero(positive & ~np.r_[False, positive[:-1]])
    ends = np.flatnonzero(positive & ~np.r_[positive[1:], False])
    lengths = ends - starts + 1
    drawup = e - np.minimum.accumulate(e)
    end = int(np.argmax(drawup))
    start = int(np.argmin(e[:end + 1]))
    dtau = p["alpha"] * p["dt"]
    peak = int(np.argmax(delta))
    method = "moving" if p.get("opinion_method", "measure") == "measure_moving" else "fixed"
    diagnostic = result["diagnostics"]
    residuals = [float(diagnostic[name]) for name in ("max_node_mass_residual", "max_fixed_degree_residual")]
    if not np.isfinite(residuals).all() or min(residuals) < 0:
        raise ProtocolError("conservation residuals must be finite nonnegative maxima")
    row = {
        "method": method, "id": task["id"], **p, "physical_opportunities": expected,
        "saved_states": len(frames), "initial_edge_energy": float(e[0]), "final_edge_energy": float(e[-1]),
        "positive_energy_steps": int(positive.sum()), "positive_energy_runs": len(starts),
        "max_energy_increment": float(delta[peak]), "max_increment_tau": (peak + 1) * dtau,
        "max_drawup": float(drawup[end]), "drawup_fraction": float(drawup[end] / e[0]),
        "drawup_start_step": start, "drawup_end_step": end,
        "drawup_start_tau": start * dtau, "drawup_end_tau": end * dtau,
        "positive_variation_fraction": float(delta[positive].sum() / e[0]),
        "longest_positive_run_steps": int(lengths.max()) if len(lengths) else 0,
        "longest_positive_run_tau": float(lengths.max() * dtau) if len(lengths) else 0.,
        "positive_duration_tau": float(positive.sum() * dtau),
        "final_rewiring_budget": float(r[-1]), "final_motion_budget": float(m[-1]),
        "positive_rewiring_steps": int(np.count_nonzero(np.diff(r) > tolerance)),
        "positive_motion_steps": int(np.count_nonzero(np.diff(m) > tolerance)),
        "positive_cumulative_rewiring": bool(np.any(r > tolerance)),
        "positive_cumulative_motion": bool(np.any(m > tolerance)),
        "positive_final_motion": bool(m[-1] > tolerance),
        "max_abs_budget_residual": float(np.max(np.abs(e - e[0] - r - m))),
        "max_node_mass_residual": residuals[0], "max_fixed_degree_residual": residuals[1],
        "backend": diagnostic.get("backend"),
    }
    for tau in (24, 30):
        step = round(tau / dtau)
        if step <= expected:
            loss = float(e[0] - e[step])
            row[f"rewiring_fraction_tau{tau}"] = float(-r[step] / loss) if abs(loss) > tolerance else None
    steps = [{"method": method, "id": task["id"], "step_end": int(i + 1), "tau_end": float((i + 1) * dtau),
              "increment_E_star": float(delta[i]), "order_exponent": int(np.floor(np.log10(delta[i])))}
             for i in np.flatnonzero(positive)]
    return row, steps, {**arrays, "tau": np.arange(expected + 1) * dtau}


def _validate_parameters(task, expected):
    p = Parameters(**task["parameters"])
    p.validate()
    method = "moving" if p.opinion_method == "measure_moving" else "fixed"
    key = method, coordinate(asdict(p))
    if key not in expected or asdict(p) != asdict(expected[key]):
        raise ProtocolError(f"channel source parameters differ from the declared design: {key}")
    payload = task["payload"]
    request = payload["request"]
    declared_request = measure_request("validation", p, final_state=False)
    for name in ("dynamics", "recommender", "resolution", "confidence_mode", "initial", "moving"):
        if request.get(name) != declared_request.get(name):
            raise ProtocolError(f"channel request {name} differs from its declared scientific parameters")
    if (not payload.get("budgets") or request["record_every"] != 1
            or request["steps"] != round(p.horizon / (p.alpha * p.dt))
            or request["noise_diffusion"] != 0 or request["stopping"]["mode"] != "fixed_steps"
            or request["dt"] != p.dt or payload["physical_dt"] != p.dt
            or request["opinion_bins"] != p.bins or request["population"] != p.population
            or request["out_degree"] != p.degree or request["recommendation_count"] != p.recommendations
            or request["resolution"]["opinion_quadrature_points"] != p.quadrature
            or request["dynamics"]["opinion_method"] != p.opinion_method
            or request["dynamics"]["tolerance"] != p.epsilon
            or request["dynamics"]["influence"] != p.alpha
            or request["dynamics"]["rewiring_rate"] != p.q
            or request["recommender"]["opinion_tolerance"] != p.opinion_tolerance):
        raise ProtocolError("channel trace request differs from its declared physical protocol")
    initial = request["initial"]
    if initial.get("opinion_min") != -1 or initial.get("opinion_max") != 1 or initial.get("edge"):
        raise ProtocolError("channel initialization differs from uniform random mixing on [-1,1]")
    if method == "moving":
        uniform = initial["type"] == "uniform"
    else:
        masses = np.asarray(initial.get("probabilities", []), dtype=float)
        uniform = (initial["type"] == "categorical" and masses.shape == (p.bins,)
                   and np.allclose(masses, 1 / p.bins, atol=1e-15, rtol=0))
    if not uniform:
        raise ProtocolError("channel comparison requires the declared uniform initialization")
    return key


def summarize(rows):
    """Aggregate only within each numerical representation."""
    result = {}
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        active = [row for row in group if row["positive_energy_steps"]]
        result[method] = {
            "trajectories": len(group), "physical_opportunities": sum(row["physical_opportunities"] for row in group),
            "trajectories_with_energy_increase": len(active),
            "positive_energy_steps": sum(row["positive_energy_steps"] for row in group),
            "positive_rewiring_steps": sum(row["positive_rewiring_steps"] for row in group),
            "positive_motion_steps": sum(row["positive_motion_steps"] for row in group),
            "trajectories_with_positive_local_motion": sum(row["positive_motion_steps"] > 0 for row in group),
            "trajectories_with_positive_final_motion": sum(row["positive_final_motion"] for row in group),
            "trajectories_with_positive_cumulative_motion": sum(row["positive_cumulative_motion"] for row in group),
            "active_with_longest_run_at_most_three_steps": sum(row["longest_positive_run_steps"] <= 3 for row in active),
            "drawup_at_least_0_01_percent": sum(row["drawup_fraction"] >= 1e-4 for row in group),
            **{name: max(row[name] for row in group) for name in (
                "max_energy_increment", "max_drawup", "drawup_fraction", "max_abs_budget_residual",
                "max_node_mass_residual", "max_fixed_degree_residual", "longest_positive_run_tau",
            )},
        }
    return result


def analyze(sources, output, *, horizon=30., bins=241, owned_run=False):
    """Authenticate existing producer cohorts without adopting them as fresh cache."""
    output = Path(output).resolve()
    roots = [Path(source).resolve() for source in sources]
    if not roots or any(output == root or output.is_relative_to(root) and not owned_run for root in roots):
        raise ValueError("analysis output must be separate from every source run")
    expected = {}
    for task in design(horizon=horizon, bins=bins)["tasks"]:
        p = Parameters(**task["parameters"])
        method = "moving" if p.opinion_method == "measure_moving" else "fixed"
        expected[method, coordinate(task["parameters"])] = p
    rows, step_rows, origins, arrays, seen = [], [], [], {}, {}
    for root in roots:
        plan = read_plan(root / "plan.json")
        binding = json.loads((root / "binding.json").read_text())
        build_manifest = json.loads((root / "build" / "manifest.json").read_text())
        if (binding["plan_fingerprint"] != plan["plan_fingerprint"]
                or binding["binary_sha256"] != build_manifest["binary_sha256"]
                or binding["source_fingerprint"] != build_manifest["source_fingerprint"]):
            raise ProtocolError("channel producer binding differs from plan/build manifest")
        binary = root / "build" / "paper-theory-engine"
        if binary.exists() and sha(binary) != binding["binary_sha256"]:
            raise ProtocolError("channel producer binary changed")
        provenance = root / "provenance.json"
        declared = ({name.replace("\\", "/"): digest for name, digest in
                     json.loads(provenance.read_text()).get("raw_record_sha256", {}).items()}
                    if provenance.exists() else {})
        record_hashes = {}
        source_id = fingerprint({"plan": plan["plan_fingerprint"], "binding": binding})
        for task in plan["tasks"]:
            key = _validate_parameters(task, expected)
            if key in seen:
                raise ProtocolError(f"duplicate fixed/moving channel configuration: {key}")
            relative = "raw/" + task["id"] + ".msgpack.lz4"
            path = root / relative
            digest = sha(path)
            if declared and declared.get(relative) != digest:
                raise ProtocolError("channel raw record differs from published provenance")
            saved = read_record(path)
            if saved["task"] != task:
                raise ProtocolError("channel raw task differs from its frozen plan")
            row, steps, curve = trace_statistics(task, saved["result"])
            row.update(source_id=source_id, source_task_id=task.get("source_task_id"),
                       source_plan_fingerprint=plan["plan_fingerprint"],
                       producer_binary_sha256=binding["binary_sha256"], raw_sha256=digest)
            rows.append(row)
            step_rows.extend(steps)
            seen[key] = task["id"]
            record_hashes[relative] = digest
            p = task["parameters"]
            if coordinate(p) == ("deffuant", .2, "opinion_random", 4., 10.):
                method = key[0]
                arrays[method + "_tau"] = curve["tau"]
                arrays[method + "_energy_fraction"] = curve["edge_energy"] / curve["edge_energy"][0]
                if method == "fixed":
                    start, end = row["drawup_start_step"], row["drawup_end_step"]
                    for name, values in curve.items():
                        if name in ("edge_energy", "budget_rewire", "budget_motion"):
                            arrays["fixed_window_" + name + "_percent"] = (
                                (values[start:end + 1] - values[start]) / curve["edge_energy"][0] * 100
                            )
                    arrays["fixed_window_tau"] = curve["tau"][start:end + 1]
        try:
            source_location = Path(os.path.relpath(root, output)).as_posix()
        except ValueError:
            source_location = None  # Different drive; the dataset identity remains portable.
        origins.append({
            "source_id": source_id, "owner_relative_source_location": source_location,
            "plan_fingerprint": plan["plan_fingerprint"], "plan_sha256": sha(root / "plan.json"),
            "binding": binding, "binding_sha256": sha(root / "binding.json"),
            "build_manifest_sha256": sha(root / "build" / "manifest.json"),
            "original_raw_sha256": record_hashes,
        })
    if seen.keys() != expected.keys():
        raise ProtocolError(f"incomplete channel comparison; missing {len(expected.keys() - seen.keys())} configurations")
    rows.sort(key=lambda row: (row["method"], coordinate(row)))
    representatives = [row for row in rows if coordinate(row) == ("deffuant", .2, "opinion_random", 4., 10.)]
    summary = {
        "schema": SCHEMA, "bins": bins, "horizon_tau": horizon, "sign_tolerance_E_star": TOLERANCE,
        "definitions": {
            "energy_increment": "U_E(n+1)-U_E(n), from every physical opportunity; positive if >1e-12 E_star",
            "drawup_fraction": "max_n [U_E(n)-min_{m<=n}U_E(m)] / U_E(0)",
            "positive_variation_fraction": "sum of energy increments exceeding 1e-12 E_star, divided by U_E(0)",
            "longest_positive_run_tau": "longest contiguous run of above-threshold positive increments times alpha*dt",
            "fixed_M": "edge energy after the fixed-grid endpoint transport minus energy after frozen-opinion replacement",
            "moving_M": "edge energy after endpoint transport and common-support compression minus energy after frozen-support replacement",
            "normalization": "each representation's native initial edge energy; no terminal-reference subtraction",
            "initial_state": "same uniform continuous initialization design; distinct fixed-cell and moving-support representations",
        },
        "results": summarize(rows), "representative_configuration": {
            "dynamics": "deffuant", "epsilon": .2, "recommender": "opinion_random", "steepness": 4., "ratio": 10.,
        }, "representatives": representatives,
        "hk_opinion4_r2_tau24": [{k: row.get(k) for k in ("method", "epsilon", "rewiring_fraction_tau24")}
                                   for row in rows if row["dynamics"] == "hk" and row["recommender"] == "opinion_random"
                                   and row["steepness"] == 4 and row["ratio"] == 2],
    }
    output.mkdir(parents=True, exist_ok=True)
    write_dict_rows(output / "trajectories.csv", rows)
    write_dict_rows(output / "positive_steps.csv", step_rows)
    np.savez_compressed(output / "comparison_curves.npz", **arrays)
    atomic_json(output / "summary.json", summary)
    products = ("trajectories.csv", "positive_steps.csv", "comparison_curves.npz", "summary.json")
    atomic_json(output / "analysis_manifest.json", {
        "schema": SCHEMA, "sources": origins, "analysis_entrypoint_sha256": sha(Path(__file__)),
        "products": {name: sha(output / name) for name in products},
    })
    return summary


def read_analysis(directory):
    """Offline rendering authenticates compact local products, not source disks."""
    directory = Path(directory)
    manifest = json.loads((directory / "analysis_manifest.json").read_text())
    if manifest["schema"] != SCHEMA:
        raise ProtocolError("unsupported channel analysis schema")
    required = {"trajectories.csv", "positive_steps.csv", "comparison_curves.npz", "summary.json"}
    if set(manifest["products"]) != required:
        raise ProtocolError("channel analysis manifest must authenticate every required product")
    for name, digest in manifest["products"].items():
        if sha(directory / name) != digest:
            raise ProtocolError(f"channel analysis product changed: {name}")
    summary = json.loads((directory / "summary.json").read_text())
    rows = [{name: parse_csv_scalar(value) for name, value in row.items()}
            for row in csv_rows(directory / "trajectories.csv")]
    with np.load(directory / "comparison_curves.npz", allow_pickle=False) as archive:
        curves = {name: archive[name].copy() for name in archive.files}
    return summary, rows, curves, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "analyze", "plot"))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--fixed-run", type=Path)
    parser.add_argument("--moving-run", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--micro-root", type=Path)
    parser.add_argument("--meso-root", type=Path)
    parser.add_argument("--backend", choices=("purego", "accelerate", "openblas"),
                        default="accelerate" if platform.system() == "Darwin" else "purego")
    parser.add_argument("--concurrency", type=parse_concurrency, default=2)
    parser.add_argument("--task-timeout", type=float, default=3600.)
    parser.add_argument("--horizon", type=float, default=30.)
    args = parser.parse_args(argv)
    if args.action in ("plan", "run"):
        if args.run_dir is None or args.fixed_run or args.moving_run:
            parser.error("plan/run requires --run-dir and does not accept existing source runs")
        root = args.run_dir.resolve()
        root.mkdir(parents=True, exist_ok=True)
        acquire_lock(root / ".lock")
        try:
            plan = freeze_plan(root / "plan.json", design(horizon=args.horizon))
            if args.action == "plan":
                print(json.dumps({"plan_fingerprint": plan["plan_fingerprint"], "trajectories": len(plan["tasks"])}))
                return plan
            if args.micro_root is None or args.meso_root is None:
                parser.error("run requires --micro-root and --meso-root")
            if not np.isfinite(args.task_timeout) or args.task_timeout <= 0:
                parser.error("task-timeout must be finite and positive")
            binding = build(root / "build", args.meso_root.resolve(), args.micro_root.resolve(), args.backend)
            freeze_manifest(root / "binding.json", {
                "plan_fingerprint": plan["plan_fingerprint"], "binary_sha256": binding["binary_sha256"],
                "source_fingerprint": binding["source_fingerprint"],
            })
            (root / "raw").mkdir(exist_ok=True)
            started = time.monotonic()
            complete = []

            def done(task, result):
                complete.append(task["id"])
                print(json.dumps({"completed": len(complete), "planned": len(plan["tasks"]),
                                  "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)

            run_tasks(lambda task: run_one(task, binding["binary"], root / "raw", timeout=args.task_timeout),
                      plan["tasks"], args.concurrency, on_result=done)
        finally:
            release_lock(root / ".lock")
        output = args.output_dir or root / "analysis"
        result = analyze([root], output, horizon=args.horizon, owned_run=True)
        from .channel_diagnostic_figures import plot

        plot(output)
        return result
    if args.action == "analyze":
        if args.output_dir is None:
            parser.error("analyze requires --output-dir")
        if args.run_dir is not None and not args.fixed_run and not args.moving_run:
            sources = [args.run_dir]
        elif args.run_dir is None and args.fixed_run is not None and args.moving_run is not None:
            sources = [args.fixed_run, args.moving_run]
        else:
            parser.error("use one --run-dir or both --fixed-run and --moving-run")
        return analyze(sources, args.output_dir, horizon=args.horizon)
    if args.run_dir is None or args.fixed_run or args.moving_run:
        parser.error("plot requires the compact analysis directory as --run-dir")
    from .channel_diagnostic_figures import plot

    return plot(args.run_dir, args.output_dir)


if __name__ == "__main__":
    main()
