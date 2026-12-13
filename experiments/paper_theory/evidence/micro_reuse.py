"""Read-only inventory of microscopic observations and continuation candidates.

An observation histogram is not a simulator checkpoint. In particular, a fixed
6000-step record cannot be promoted to a naturally stopped 20000-step result.
This module authenticates existing observations without loading shared pairs,
and identifies full checkpoints that the runtime may validate for continuation.
It never executes a solver, changes a source, or imports records into a cache.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import math
from pathlib import Path

import lz4.frame
import msgpack
import numpy as np

from common.experiments.plans import dataset_directory, read_plan
from common.io.json import atomic_json, fingerprint, read_json, sha
from common.io.records import decode_array, record_path
from common.runtime.failures import ProtocolError
from theory.runtime.records import read_micro

from .bundle import Bundle


PHYSICAL_FIELDS = (
    "dynamics", "recommender", "epsilon", "alpha", "ratio", "degree",
    "recommendations", "population", "dt", "steepness",
)


def process_coordinates(task):
    """Match physical process coordinates, never a rewritten source task ID.

    Observation grids, recording intervals and horizons are not dynamics.
    Opinion-score support affects OpinionRandom only. An initial seed match
    remains a candidate until the runtime authenticates the full initial hash.
    """
    p = task["parameters"]
    values = {key: p[key] for key in PHYSICAL_FIELDS}
    if p["recommender"] == "opinion_random":
        values["opinion_tolerance"] = p["opinion_tolerance"]
    return {
        "parameters": values,
        **{key: task[key] for key in ("initial_seed", "process_seed", "selection")},
    }


def _step_count(task):
    p = task["parameters"]
    return math.ceil(p["horizon"] / (p["alpha"] * p["dt"]) - 1e-12)


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"invalid checkpoint {name}")
    return value


def _checkpoint_metadata(metadata, task):
    """Check the native header's physical fields before offering a candidate."""
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint has no physical metadata")
    p = task["parameters"]
    rule = {"hk": "HK", "deffuant": "Deffuant"}[p["dynamics"]]
    factory = {"random": "Random", "opinion_random": "OpinionRandom",
               "structure_random_l0": "StructureRandom"}[p["recommender"]]
    if task["selection"] == "ranked":
        factory = {"OpinionRandom": "Opinion", "StructureRandom": "Structure"}.get(factory, factory)
    expected = {
        "DynamicsType": rule, "NodeCount": p["population"],
        "NodeFollowCount": p["degree"], "RecsysFactoryType": factory,
        "RecsysCount": p["recommendations"], "PostRetainCount": 1,
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("checkpoint physical metadata differs from source task")
    dynamics = metadata.get(rule + "Params", {})
    if any(dynamics.get(key) != value for key, value in {
        "Tolerance": p["epsilon"], "Influence": p["alpha"],
        "RewiringRate": p["alpha"] * p["ratio"], "RepostRate": 0,
    }.items()):
        raise ValueError("checkpoint dynamics differs from source task")
    rec = metadata.get("RecSysParams", {})
    if (rec.get("Steepness") != p["steepness"]
            or rec.get("Tolerance") != p["opinion_tolerance"]
            or rec.get("NoiseStd") != 0 or rec.get("OpRandomNoiseStd") != 0
            or rec.get("RandomRatio", 0) != 0):
        raise ValueError("checkpoint recommender differs from source task")


def checkpoint_candidate(reference, task, result, root):
    """Verify a declared native checkpoint; runtime restoration remains required.

    Unreferenced files are not searched. A checkpoint for a different task or
    seed cannot supply the state of a matching observation histogram.
    """
    if reference is None:
        return {"status": "absent", "reason": "no full microscopic checkpoint recorded"}
    try:
        path = Path(reference["path"])
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        digest = sha(path)
        if digest != reference["sha256"]:
            raise ValueError("checkpoint content hash mismatch")
        completed = _integer(reference["completed_step"], "completed step")
        stable = _integer(reference["stable_steps"], "stable steps")
        if (reference["initial_hash"] != result["initial_hash"]
                or reference["process_seed"] != task["process_seed"]):
            raise ValueError("checkpoint initial/process identity differs from source")
        if completed != result["frames"][-1]["step"]:
            raise ValueError("checkpoint and observation endpoints differ")
        opener = lz4.frame.open if path.suffix == ".lz4" else Path.open
        with opener(path, "rb") as stream:
            snapshot = msgpack.unpack(stream, raw=False, strict_map_key=False, ext_hook=decode_array)
        if (not isinstance(snapshot, dict) or snapshot.get("CompletedStep") != completed or snapshot.get("StableSteps") != stable
                or snapshot.get("Research") is not None):
            raise ValueError("checkpoint step/stability metadata differs or requires a research runner")
        _checkpoint_metadata(snapshot["Metadata"], task)
        state = msgpack.unpackb(snapshot["Data"], raw=False, strict_map_key=False, ext_hook=decode_array)
        required = {"Graph", "Opinions", "Posts", "RecsysDumpData", "RNGStates", "CurStep"}
        if (not isinstance(state, dict) or not required <= state.keys() or not state["RNGStates"]
                or state["CurStep"] != completed + 1
                or len(state["Opinions"]) != task["parameters"]["population"]):
            raise ValueError("checkpoint lacks complete model/RNG state")
        return {
            "status": "candidate_for_runtime_validation", "path": str(path), "sha256": digest,
            "completed_step": completed, "stable_steps": stable,
            "reason": "native state/hash verified; runtime must restore with branch=false and validate producer/initial identity",
        }
    except (OSError, EOFError, KeyError, TypeError, ValueError, RuntimeError, msgpack.UnpackException) as error:
        return {"status": "invalid", "reason": str(error)}


def _observation(task, result, root, *, digest=None, authentication=None):
    frames = result["frames"]
    times = np.asarray([frame["time"] for frame in frames], dtype=float)
    if (not len(times) or not np.isfinite(times).all() or times[0] != 0
            or np.any(np.diff(times) <= 0)):
        raise ProtocolError("invalid microscopic observation time grid")
    final = frames[-1]
    if final.get("step") != times[-1] / task["parameters"]["dt"]:
        raise ProtocolError("microscopic final step/time mismatch")
    checkpoint = checkpoint_candidate(result.get("checkpoint"), task, result, root)
    stopping_valid, stopping_error = False, None
    if task.get("micro_stopping"):
        from theory.runtime.completed import micro_endpoint

        try:
            micro_endpoint(task, result)
            stopping_valid = True
        except (KeyError, TypeError, ValueError) as error:
            stopping_error = str(error)
    return {
        "id": task["id"], "source": str(root), "sha256": digest,
        "authentication": authentication, "coordinates": process_coordinates(task),
        "initial_hash": result["initial_hash"], "roles": task.get("roles", []),
        "observation_bins": task["parameters"]["bins"], "recorded_points": len(frames),
        "observed_t": float(times[-1]), "observed_tau": float(times[-1] * task["parameters"]["alpha"]),
        "micro_stopping": task.get("micro_stopping"), "stopping": result.get("stopping"),
        "stopping_valid": stopping_valid, "stopping_error": stopping_error,
        "checkpoint": checkpoint,
        "continuation_status": ("candidate_for_runtime_validation" if checkpoint["status"] == "candidate_for_runtime_validation"
                                else "replay_required"),
    }


def source_observations(source):
    """Yield verified microscopic records while never resolving a shared pair."""
    root = dataset_directory(Path(source))
    plan = read_plan(root / "plan.json")
    raw_available = (root / "micro" / "raw").is_dir()
    with ExitStack() as stack:
        bundle = None if raw_available else stack.enter_context(Bundle(root))
        migrated = read_json(root / "migration_manifest.json") if (root / "migration_manifest.json").is_file() else None
        if migrated is not None and migrated["identity"]["plan_fingerprint"] != plan["plan_fingerprint"]:
            raise ProtocolError("migration manifest plan differs")
        for task in plan["tasks"]:
            if task["kind"] != "micro":
                continue
            if bundle is not None:
                entry = bundle.manifest["records"].get(task["id"])
                if entry is None:
                    continue
                # An explicit unpaired view reads only the micro documents.
                fields = ("rho", "edge", "microscopic_opinions") if task.get("micro_stopping") else False
                result = bundle.record({**task, "unpaired": True}, fields=fields)["result"]
                result.update(entry.get("trace_metadata", {}))
                for name in ("stopping", "checkpoint"):
                    if name in entry:
                        result[name] = entry[name]
                yield _observation(task, result, root, authentication="authenticated observation documents")
                continue
            path = record_path(root / "micro" / "raw", task["id"])
            if not path.is_file():
                continue
            digest = sha(path)
            authentication = "record completion/content footer and frozen task"
            if migrated is not None:
                declaration = migrated["records"][task["id"]]
                if (Path(declaration["path"].replace("\\", "/")).as_posix() != path.relative_to(root).as_posix()
                        or declaration["sha256"] != digest):
                    raise ProtocolError("migration raw content/path differs")
                authentication += "; migration SHA256"
            record = read_micro(path, resolve_pair=False)
            if record["task"] != task:
                raise ProtocolError("microscopic raw task differs from frozen plan")
            yield _observation(task, record["result"], root, digest=digest, authentication=authentication)


def _completed_for_target(observation, target):
    stopping = observation.get("stopping")
    if (not observation["stopping_valid"] or not stopping
            or observation.get("micro_stopping") != target.get("micro_stopping")):
        return False
    executed = stopping.get("executed_steps")
    maximum = _step_count(target)
    if executed != observation["observed_t"] / target["parameters"]["dt"]:
        return False
    return (
        stopping.get("stop_reason") == "halt" and isinstance(executed, int) and 0 < executed <= maximum
        and stopping.get("stable_steps", 0) > 60
    ) or (
        stopping.get("stop_reason") == "horizon" and executed == maximum
    )


def audit(sources, *, target_plan=None):
    """Return observation coverage and honest reuse status, without simulation."""
    roots = list(dict.fromkeys(str(dataset_directory(Path(source))) for source in sources))
    records = [record for source in roots for record in source_observations(source)]
    report = {
        "schema": 1, "sources": roots, "records": records,
        "counts": dict(Counter(record["continuation_status"] for record in records)),
        "interpretation": "fixed-horizon observations remain reusable observations; exact continuation requires full state, RNG and stable-count validation; no solver was run",
    }
    if target_plan is not None:
        plan = read_plan(Path(target_plan)) if not isinstance(target_plan, dict) else target_plan
        grouped = defaultdict(list)
        for record in records:
            grouped[fingerprint(record["coordinates"])].append(record)
        targets = []
        for task in plan["tasks"]:
            if task["kind"] != "micro":
                continue
            matches = grouped[fingerprint(process_coordinates(task))]
            complete = [r for r in matches if _completed_for_target(r, task)]
            candidates = [r for r in matches if r["checkpoint"]["status"] == "candidate_for_runtime_validation"
                          and r["checkpoint"]["completed_step"] <= _step_count(task)
                          and r["micro_stopping"] == task.get("micro_stopping")]
            state = ("completed_observation" if complete else "candidate_for_runtime_validation" if candidates
                     else "replay_required" if matches else "new_process")
            targets.append({"id": task["id"], "status": state,
                            "sources": [{"source": r["source"], "id": r["id"]} for r in matches]})
        report.update(target_plan_fingerprint=plan.get("plan_fingerprint"), target_tasks=targets,
                      target_counts=dict(Counter(task["status"] for task in targets)))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True,
                        help="explicit raw dataset or authenticated observation bundle; repeatable")
    parser.add_argument("--target-plan", type=Path, help="optional frozen pure-micro plan.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    roots = [dataset_directory(source) for source in args.source]
    if any(output == root or output.is_relative_to(root) for root in roots):
        parser.error("output-dir must be outside the read-only source datasets")
    result = audit(roots, target_plan=args.target_plan)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "micro_reuse_audit.json", result)
    print({"records": len(result["records"]), **result["counts"],
           **({"target_counts": result["target_counts"]} if "target_counts" in result else {})}, flush=True)
    return result


if __name__ == "__main__":
    main()
