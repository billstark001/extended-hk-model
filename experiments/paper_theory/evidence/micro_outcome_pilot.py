"""Generate a bounded no-data finite-N event pilot through the actual SMP runtime.

All account stepping, candidate exclusions and weighted lists belong to SMP.
The study adapter records exact min/max and sorted gaps every opportunity.
This small pilot validates the observation/distribution workflow, not a phase map.
"""

import argparse
import json
import subprocess
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from common.io.json import atomic_json, fingerprint, sha
from theory.parameters import Parameters
from theory.runtime.measure import measure_request
from theory.runtime.protocol import POPULATION_POLICIES, read_response, task_line

from .outcomes import SCHEMA, from_micro_result, summarize


def design(*, horizon=20.0, population=24, initials=2, processes=4):
    """Keep Xi0 fixed across conditional processes and both opinion rules."""
    if not 1 <= initials <= 8 or not 1 <= processes <= 16 or not 8 <= population <= 100 or not 0 < horizon <= 40:
        raise ValueError("pilot bounds: initials<=8, processes<=16, 8<=N<=100, 0<tau<=40")
    from smp_meso_bindings.kinetic_runner import prepare_kinetic_request
    base = Parameters(alpha=.2, ratio=2, population=population, degree=3, recommendations=4, bins=9,
                      quadrature=3, horizon=horizon, record_tau=.2, recommender="opinion_random", steepness=4)
    laws = {
        "connected": {"type": "uniform", "minimum": -.2, "maximum": .2, "clip_minimum": -.2, "clip_maximum": .2, "components": []},
        "separated": {"type": "gaussian_mixture", "minimum": -1., "maximum": 1., "clip_minimum": -1., "clip_maximum": 1.,
                      "components": [{"weight": .5, "mean": -.3, "std": .001}, {"weight": .5, "mean": .3, "std": .001}]},
        "rare_bridge": {"type": "gaussian_mixture", "minimum": -1., "maximum": 1., "clip_minimum": -1., "clip_maximum": 1.,
                        "components": [{"weight": .49, "mean": -.3, "std": .001}, {"weight": .02, "mean": 0., "std": .001},
                                       {"weight": .49, "mean": .3, "std": .001}]},
    }
    tasks = []
    for law_name, law in laws.items():
        for rule in ("hk", "deffuant"):
            for initial in range(initials):
                for process in range(processes):
                    p = replace(base, dynamics=rule)
                    request = prepare_kinetic_request(measure_request("micro-pilot", p))
                    payload = {"kind": "micro_only", "request": request, "physical_dt": 1., "snapshot_steps": [],
                               "initial_rng": "split", **POPULATION_POLICIES, "compact_records": True,
                               "init_seed": 17000 + initial, "process_seed": 24000 + initial * 100 + process,
                               "selection": "weighted", "network": "fixed", "microscopic_initial": law,
                               "micro_options": {"post_retain_count": 1, "repost_rate": 0., "recommendation_noise_std": 0.},
                               "record_policy": "outcome",
                               "outcome_protocol": {"schema": SCHEMA, "diameter_tolerance": .01, "certify_separation": True}}
                    identifier = "micro_event_" + fingerprint(payload)[:20]
                    payload["id"] = identifier
                    tasks.append({"id": identifier, "law": law_name, "dynamics": rule, "initial": initial, "process": process, "payload": payload})
    return {"schema": "micro-outcome-pilot-20261211-v1", "scope": "bounded software/pilot study; no S4 continuation, convergence or population phase-map claim",
            "parameters": base.to_dict(), "initials": initials, "processes": processes, "tasks": tasks}


def run(directory, *, binary=None, meso_root=None, micro_root=None, **settings):
    directory = Path(directory).resolve()
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("pilot directory must be empty; use a fresh dataset for changed sources/observations")
    directory.mkdir(parents=True, exist_ok=True)
    plan = design(**settings)
    atomic_json(directory / "plan.json", plan)
    if binary is None:
        from ..runtime.build import build

        model_root = Path(__file__).resolve().parents[3]
        manifest = build(directory / "build", Path(meso_root or model_root.parent / "social-media-mesoscopic-models"),
                         Path(micro_root or model_root.parent / "social-media-models"), "purego")
        binary = Path(manifest["binary"])
    else:
        binding_path = Path(binary).resolve().parent / "manifest.json"
        if not binding_path.is_file():
            raise ValueError("an external binary requires its source/backend/binary manifest.json beside it")
        manifest = json.loads(binding_path.read_text(encoding="utf-8"))
    binary = Path(binary).resolve()
    before = sha(binary)
    if manifest["binary_sha256"] != before:
        raise ValueError("external binary differs from its frozen source binding")
    groups, hashes, records = defaultdict(list), defaultdict(set), []
    for task in plan["tasks"]:
        process = subprocess.run([str(binary)], input=task_line(task["payload"]), text=True, capture_output=True, check=True)
        result = read_response(process.stdout, task["id"])
        outcome = from_micro_result(result, epsilon=plan["parameters"]["epsilon"], initial=task["initial"], process=task["process"])
        groups[(task["law"], task["dynamics"])].append(outcome)
        hashes[(task["law"], task["initial"])].add(result["initial_hash"])
        records.append({"id": task["id"], "initial_hash": result["initial_hash"], "outcome": outcome, "result": result})
    if any(len(values) != 1 for values in hashes.values()):
        raise ValueError("full microscopic initial state changed across conditional processes/rules")
    if sha(binary) != before:
        raise ValueError("runtime binary changed during the pilot")
    # Bulk per-opportunity observations stay in the external run directory.
    atomic_json(directory / "records.json", {"records": records})
    summary = {"schema": plan["schema"], "scope": plan["scope"], "plan_fingerprint": fingerprint(plan), "binary_sha256": before,
               "runtime_binding": manifest, "record_sha256": sha(directory / "records.json"), "tasks": len(plan["tasks"]), "actual_population": plan["parameters"]["population"],
               "initials": plan["initials"], "conditional_processes": plan["processes"],
               "initial_hashes": {f"{law}/{initial}": next(iter(values)) for (law, initial), values in hashes.items()},
               "cohorts": {f"{law}/{rule}": summarize(rows) for (law, rule), rows in groups.items()}}
    atomic_json(directory / "summary.json", summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--binary", type=Path)
    p.add_argument("--meso-root", type=Path)
    p.add_argument("--micro-root", type=Path)
    p.add_argument("--horizon", type=float, default=20.)
    p.add_argument("--population", type=int, default=24)
    p.add_argument("--initials", type=int, default=2)
    p.add_argument("--processes", type=int, default=4)
    a = p.parse_args(argv)
    result = run(**vars(a))
    print(json.dumps({"tasks": result["tasks"], "scope": result["scope"], "summary": str(a.directory / "summary.json")}, indent=2))


if __name__ == "__main__":
    main()
