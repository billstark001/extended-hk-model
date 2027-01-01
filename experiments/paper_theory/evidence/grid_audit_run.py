"""Moving-support prediction grids sharing one microscopic ensemble per start."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from contextlib import closing
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from common.experiments import plans
from common.experiments.execution import TaskAdapter, execute_tasks
from common.experiments.lifecycle import interruptible, session_lock
from common.io.json import atomic_json, fingerprint, read_json, sha
from common.runtime.concurrency import validate_concurrency
from common.runtime.failures import ProtocolError
from common.storage.documents import DocumentStore, DocumentWrite, DocumentWriter, decode_document, encode_document
from theory.runtime.population import binary_result, population_request

from ..runtime.build import build
from .main_design import StudyDesign, formal_settings
from .protocol import KERNELS, PROTOCOL
from .storage import DATABASE

_FORMAL = formal_settings()
_MATCHED = StudyDesign(_FORMAL).topic_base("matched")
BINS = tuple(b for b, q, dt in _FORMAL.controls if (q, dt) == (_MATCHED.quadrature, _MATCHED.dt))
REFERENCE = _MATCHED.bins
COMPARISON = min(BINS)
WORKING_SET = 1 << 30
RAW = "grid_audit.raw.v1"
RECEIPT = "grid_audit.receipts.v1"


def design(epsilons=_FORMAL.epsilons, *, initials=4, processes=16, horizon=30.0, bins=BINS):
    """Vary prediction resolution only. Process seeds are reused across epsilon values."""
    epsilons, bins = list(epsilons), list(bins)
    if not epsilons or len(set(epsilons)) != len(epsilons) or any(not 0 < e <= 2 for e in epsilons):
        raise ValueError("expected distinct positive confidence radii <= 2")
    if REFERENCE not in bins or len(set(bins)) != len(bins) or any(type(b) is not int or b < COMPARISON for b in bins):
        raise ValueError(f"expected distinct integer grid sizes >= {COMPARISON} including the reference grid")
    if type(initials) is not int or initials < 1 or type(processes) is not int or not 1 <= processes <= 100:
        raise ValueError("positive initial count and 1 to 100 processes per initial required")
    if (
        not math.isfinite(horizon)
        or horizon <= 0
        or abs(horizon / _MATCHED.alpha - round(horizon / _MATCHED.alpha)) > 1e-9
    ):
        raise ValueError(f"the time horizon must be a positive multiple of alpha={_MATCHED.alpha}")
    settings = formal_settings(horizon)
    base = StudyDesign(settings).topic_base("matched")
    recommender, steepness = KERNELS[0]
    tasks = []
    for epsilon in epsilons:
        for initial in range(initials):
            for kind, size, branch in [
                *(("pair_only", size, 0) for size in sorted(bins, reverse=True)),
                *(("micro_only", REFERENCE, branch) for branch in range(processes)),
            ]:
                p = replace(
                    base,
                    dynamics="hk",
                    recommender=recommender,
                    steepness=steepness,
                    epsilon=epsilon,
                    opinion_tolerance=epsilon,
                    ratio=10.0,
                    bins=size,
                    population=settings.matched_population,
                )
                p.validate()
                task = dict(
                    kind=kind,
                    parameters=p.to_dict(),
                    initial=initial,
                    branch=branch,
                    initial_seed=17000 + initial,
                    process_seed=24000 + initial * 100 + branch,
                    selection="weighted",
                    request_options={"snapshot_taus": [0.0, horizon]},
                )
                task["id"] = kind + "_" + fingerprint(task)[:20]
                tasks.append(task)
    return {
        "schema": 2,
        "purpose": "moving-support conditional prediction grid audit",
        "epsilons": epsilons,
        "initials": initials,
        "processes_per_initial": processes,
        "horizon_tau": horizon,
        "bins": bins,
        "reference_bins": REFERENCE,
        "comparison_bins": COMPARISON,
        "opinion_tolerance_policy": "match_epsilon",
        "analysis_protocol": {k: PROTOCOL[k] for k in ("bootstrap_samples", "bootstrap_seed", "confidence_level")},
        "tasks": tasks,
    }


def _check_plan(plan):
    """Check the frozen coordinates and identities independently of live parameter defaults."""
    content = {k: v for k, v in plan.items() if k != "plan_fingerprint"}
    if "plan_fingerprint" in plan and plan["plan_fingerprint"] != fingerprint(content):
        raise ProtocolError("grid audit plan fingerprint mismatch")
    bins, reference, eps = plan["bins"], plan["reference_bins"], plan["epsilons"]
    starts, branches = plan["initials"], plan["processes_per_initial"]
    if (
        plan["schema"] != 2
        or plan["opinion_tolerance_policy"] != "match_epsilon"
        or reference not in bins
        or len(set(bins)) != len(bins)
        or min(bins) < plan["comparison_bins"]
        or not eps
        or len(set(eps)) != len(eps)
        or starts < 1
        or branches < 1
    ):
        raise ProtocolError("invalid grid audit coordinates")
    expected = set(product(eps, range(starts), ["pair_only"], bins, [0]))
    expected.update(product(eps, range(starts), ["micro_only"], [reference], range(branches)))
    base = plan["tasks"][0]["parameters"] if plan["tasks"] else {}
    for task in plan["tasks"]:
        p = task["parameters"]
        epsilon, size = p["epsilon"], p["bins"]
        index = (epsilon, task["initial"], task["kind"], size, task["branch"])
        spec = {key: value for key, value in task.items() if key != "id"}
        if (
            index not in expected
            or task["id"] != task["kind"] + "_" + fingerprint(spec)[:20]
            or p != dict(base, bins=size, epsilon=epsilon, opinion_tolerance=epsilon)
            or p["horizon"] != plan["horizon_tau"]
            or p["opinion_method"] != "measure_moving"
            or task["initial_seed"] != 17000 + task["initial"]
            or task["process_seed"] != 24000 + task["initial"] * 100 + task["branch"]
        ):
            raise ProtocolError("inconsistent grid audit task or identity")
        expected.remove(index)
    if expected:
        raise ProtocolError("incomplete grid audit design")


def freeze(directory, plan):
    _check_plan(plan)
    return plans.freeze_plan(Path(directory) / "plan.json", plan)


def read_plan(directory):
    plan = plans.read_plan(Path(directory) / "plan.json")
    _check_plan(plan)
    return plan


def _grid_request(task):
    # Only the projected node law enters the endpoint comparison.
    options = {**task["request_options"], "snapshot_fields": ("rho",),
               "observable_fields": ("node_energy", "edge_energy")}
    return population_request({**task, "request_options": options}, inspection={})


def _request(task):
    payload = _grid_request(task)
    payload["kind"] = task["kind"]
    # The finest controls exceed the adapter's default admission budget.
    # This changes admission only, leaving the solver parameters and seeds untouched.
    if task["parameters"]["bins"] > REFERENCE:
        payload["request"]["max_request_working_set_bytes"] = WORKING_SET
    return payload


def _simulate(task, binary, directory):
    return binary_result(binary, _request(task), None, directory)


def _validate(task, result):
    micro = task["kind"] == "micro_only"
    frames = result["frames"] if micro else result["pair"]["frames"]
    p = task["parameters"]
    terminal = round(p["horizon"] / p["alpha"])
    expected = sorted({0, 1, terminal, *range(0, terminal, round(p["record_tau"] / p["alpha"]))})
    if not result.get("initial_hash") or [f["step"] for f in frames] != expected:
        raise ProtocolError(f"missing initial identity or incomplete time coverage for {task['id']}")
    prefix = "exact_" if micro else ""
    for frame in frames:
        if frame["time"] != frame["step"] or not all(
            math.isfinite(frame[prefix + k]) for k in ("node_energy", "edge_energy")
        ):
            raise ProtocolError(f"invalid time or energy for {task['id']}")
    rho = np.asarray(frames[-1]["rho" if micro else "projected_rho"])
    if rho.shape != (p["bins"],) or rho.min() < 0 or not np.isclose(rho.sum(), 1, atol=1e-9, rtol=0):
        raise ProtocolError(f"invalid final projection for {task['id']}")


def _records(connection, plan, manifest, *, require_all):
    """Check committed rows, including the producer and input of each resumable task."""
    keys = {task["id"] for task in plan["tasks"]}
    for namespace in (RAW, RECEIPT):
        rows = {row[0] for row in connection.execute("SELECT key FROM documents WHERE namespace=?", (namespace,))}
        if not rows <= keys or (require_all and rows != keys):
            raise ProtocolError("unexpected or missing grid audit records")
        if namespace == RAW:
            found = rows
        elif found != rows:
            raise ProtocolError("orphan grid audit record or receipt")
    identities: dict[int, str] = {}
    for task in plan["tasks"]:
        key = task["id"]
        if key not in found:
            continue
        body, meta = (
            connection.execute("SELECT body FROM documents WHERE namespace=? AND key=?", (ns, key)).fetchone()[0]
            for ns in (RAW, RECEIPT)
        )
        receipt = json.loads(meta)
        if (
            receipt["binding"] != fingerprint(manifest)
            or receipt["sha256"] != hashlib.sha256(body.encode()).hexdigest()
        ):
            raise ProtocolError(f"grid audit record or producer changed: {key}")
        record = decode_document(json.loads(body))
        if record["task"] != task:
            raise ProtocolError(f"grid audit record differs from frozen task: {key}")
        result = record["result"]
        _validate(task, result)
        identity = identities.setdefault(task["initial_seed"], result["initial_hash"])
        if identity != result["initial_hash"] or len(set(identities.values())) != len(identities):
            raise ProtocolError("inconsistent physical initial state across meshes or processes")
        yield record


def _check_sealed(directory):
    db = directory / DATABASE
    for suffix in ("-wal", "-journal"):
        sidecar = db.with_name(db.name + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ProtocolError(f"nonempty grid audit {suffix} requires recovery by the writer")
    return db


def _sealed(directory, frozen, manifest):
    db = _check_sealed(directory)
    uri = db.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        yield from _records(conn, frozen, manifest, require_all=True)


def _receipt(directory, frozen):
    db = _check_sealed(directory)
    receipt = read_json(directory / "execution.json")
    manifest = read_json(directory / "run_manifest.json")
    limits = read_json(directory / "request_limits.json")
    if (
        receipt["schema"] != 2
        or manifest["plan_fingerprint"] != frozen["plan_fingerprint"]
        or receipt["state"] != "complete"
        or receipt["tasks"] != len(frozen["tasks"])
        or receipt["binding_sha256"] != fingerprint(manifest)
        or limits["binding_sha256"] != receipt["binding_sha256"]
        or receipt["request_limits_sha256"] != fingerprint(limits)
        or receipt["database_sha256"] != sha(db)
    ):
        raise ProtocolError("grid audit completion receipt differs from plan, runtime or sealed database")
    return receipt, manifest


def _verified_inputs(directory, plan):
    frozen = read_plan(directory)
    if plan is not None:
        _check_plan(plan)
        if {**plan, "plan_fingerprint": frozen["plan_fingerprint"]} != frozen:
            raise ProtocolError("grid audit plan mismatch")
    receipt, manifest = _receipt(directory, frozen)
    return frozen, receipt, manifest


def verify_receipt(directory, plan=None):
    """Authenticate the sealed database for plotting without decoding individual observations."""
    return _verified_inputs(Path(directory), plan)[1]


def load_records(directory, plan=None):
    """Load authenticated observations from a completed archive without SQLite sidecars."""
    directory = Path(directory)
    frozen, _, manifest = _verified_inputs(directory, plan)
    return list(_sealed(directory, frozen, manifest))


def execute(directory, plan, concurrency, backend, *, meso_root=None, micro_root=None):
    """Seal every acknowledged task and resume only under the original solver binding."""
    validate_concurrency(concurrency)
    directory = Path(directory).resolve()
    parent = Path(__file__).resolve().parents[4]
    with session_lock(directory), interruptible():
        if (directory / DATABASE).exists() and not all(
            (directory / name).is_file() for name in ("plan.json", "run_manifest.json")
        ):
            raise ProtocolError("grid audit database lacks its original plan or run manifest")
        if (directory / "execution.json").exists() and not all(
            (directory / name).is_file() for name in (DATABASE, "request_limits.json")
        ):
            raise ProtocolError("grid audit completion receipt lacks its database or request limits")
        frozen = freeze(directory, plan)
        binding = build(
            directory / "build",
            Path(meso_root or parent / "social-media-mesoscopic-models"),
            Path(micro_root or parent / "social-media-models"),
            backend,
        )
        manifest = {
            "schema": 2,
            "plan_fingerprint": frozen["plan_fingerprint"],
            "backend": backend,
            "binary_sha256": binding["binary_sha256"],
            "source_fingerprint": binding["source_fingerprint"],
            "requests_sha256": fingerprint([_grid_request(task) for task in frozen["tasks"]]),
        }
        plans.freeze_manifest(directory / "run_manifest.json", manifest)
        # The common population request describes physics. Bind the actual operation
        # (pair_only or micro_only) and the runtime admission cap separately.
        limits = {
            "schema": 1,
            "binding_sha256": fingerprint(manifest),
            "max_request_working_set_bytes": WORKING_SET,
            "override_task_ids": [t["id"] for t in frozen["tasks"] if t["parameters"]["bins"] > REFERENCE],
            "effective_requests_sha256": fingerprint([_request(t) for t in frozen["tasks"]]),
        }
        plans.freeze_manifest(directory / "request_limits.json", limits)
        if (directory / "execution.json").exists():
            receipt, _ = _receipt(directory, frozen)
            for _ in _sealed(directory, frozen, manifest):
                pass
            return receipt
        start = time.monotonic()
        db = directory / DATABASE
        with DocumentStore(db) as store:
            complete = {rec["task"]["id"] for rec in _records(store.connection, frozen, manifest, require_all=False)}
        with DocumentWriter(db) as writer:

            def compute(task):
                before = time.monotonic()
                result = _simulate(task, binding["binary"], directory)
                _validate(task, result)
                return result, time.monotonic() - before

            def save(task, output):
                result, elapsed = output
                payload = encode_document({"task": task, "result": result})
                meta = {"elapsed_seconds": elapsed, "binding": fingerprint(manifest), "sha256": fingerprint(payload)}
                writer.put_many([DocumentWrite(RAW, task["id"], payload), DocumentWrite(RECEIPT, task["id"], meta)])

            adapter = TaskAdapter(lambda task: task["id"], lambda task: task["id"] in complete, compute, save)
            execute_tasks(frozen["tasks"], adapter, concurrency=concurrency)
        for _ in _sealed(directory, frozen, manifest):
            pass
        receipt = {
            "schema": 2,
            "state": "complete",
            "tasks": len(frozen["tasks"]),
            "reused": len(complete),
            "concurrency": concurrency,
            "elapsed_seconds": time.monotonic() - start,
            "binding_sha256": fingerprint(manifest),
            "request_limits_sha256": fingerprint(limits),
            "database_sha256": sha(db),
        }
        atomic_json(directory / "execution.json", receipt)
        return receipt
