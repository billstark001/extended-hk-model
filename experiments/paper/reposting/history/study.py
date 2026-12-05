"""Prepare, import, execute and resume through the common task lifecycle."""

from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path

import numpy as np

from common.experiments.execution import TaskAdapter, execute_tasks
from common.experiments.lifecycle import TaskJournal, interruptible, session_lock
from common.experiments.plans import coverage, freeze_manifest, freeze_plan, read_plan
from common.io.json import atomic_json, fingerprint, read_json, sha
from common.io.references import portable_path, resolve_path
from common.runtime.environment import runtime_environment
from common.runtime.failures import ProtocolError
from common.runtime.process import run_isolated

from . import design, legacy
from .store import META, HistoryStore


def prepare(directory, *, profile="formal", policies=None):
    directory = resolve_path(directory, base=Path.cwd())
    directory.mkdir(parents=True, exist_ok=True)
    plan = freeze_plan(directory / "plan.json", design.make_plan(profile, policies))
    with HistoryStore(directory) as store:
        store.bind(plan)
        for r in range(plan["parameters"]["replicates"]):
            key, value = f"fixture-r{r:02}", design.fixture(plan, r)
            saved = store.documents.get(META, key)
            if saved is not None and saved != value:
                raise ProtocolError("frozen fixture document changed")
            if saved is None:
                store.documents.put(META, key, value)
    return plan


def status(directory):
    directory = resolve_path(directory, base=Path.cwd())
    plan = read_plan(directory / "plan.json")
    with HistoryStore(directory, readonly=True) as store:
        store.bind(plan)
        complete = store.complete_ids(plan)
    return dict(
        coverage(plan["tasks"], complete), state="complete" if len(complete) == len(plan["tasks"]) else "partial"
    )


def import_legacy(source_campaign, destination, *, concurrency=1, verify_raw=False, limit=None, profile="formal"):
    destination = resolve_path(destination, base=Path.cwd())
    with session_lock(destination / "runtime"), interruptible():
        plan = (
            read_plan(destination / "plan.json")
            if (destination / "plan.json").exists()
            else prepare(destination, profile=profile)
        )
        cases = legacy.source_cases(source_campaign, plan)
        journal = TaskJournal(destination / "runtime/import")
        with HistoryStore(destination) as store:
            store.bind(plan)
            importer = dict(
                code={
                    name: sha(Path(__file__).with_name(name))
                    for name in ("study.py", "legacy.py", "store.py", "design.py")
                },
                purpose="authenticated adoption or revalidation; no native execution",
            )
            key = "importer-" + fingerprint(importer)
            if store.documents.get(META, key) is None:
                store.documents.put(META, key, importer)
            for case in cases.values():
                producer = case["producer"]
                key = "producer-" + producer["study_sha256"]
                if store.documents.get(META, key) is None:
                    store.documents.put(
                        META,
                        key,
                        dict(manifest=read_json(producer["study_path"]), original_sha256=producer["study_sha256"]),
                    )

            def cached(task):
                saved = store.get(task, plan)
                if saved is None:
                    return False
                identity, _ = legacy.authenticated_source(cases[task["id"]], verify_raw=verify_raw)
                if legacy.source_identity_content(
                    saved["provenance"].get("source_identity", {})
                ) != legacy.source_identity_content(identity):
                    raise ProtocolError("adopted source changed after its authenticated import")
                return True

            def compute(task):
                return legacy.import_record(
                    cases[task["id"]], task, plan, verify_raw=verify_raw, destination=destination
                )

            def save(task, result):
                store.put(task, plan, result)

            tasks = plan["tasks"]
            if limit is not None:
                if limit < 1:
                    raise ValueError("limit must be positive")
                # Limit counts missing tasks, rather than the beginning of a cached design.
                pending = [t for t in tasks if not cached(t)]
                tasks = pending[:limit]
            adapter = TaskAdapter(
                lambda t: t["id"], cached, compute, save, cost_group=lambda t: ("import", t["policy"])
            )
            try:
                execute_tasks(
                    tasks, adapter, concurrency=concurrency, executor="thread", journal=journal, progress=True
                )
            finally:
                journal.finish([t["id"] for t in tasks])
            result = coverage(plan["tasks"], store.complete_ids(plan))
        result["state"] = "complete" if not result["missing"] else "partial"
        atomic_json(
            destination / "import_receipt.json",
            dict(
                **result,
                source=portable_path(resolve_path(source_campaign, base=Path.cwd()), base=destination),
                path_base="manifest",
                raw_rehashed=verify_raw,
                plan_fingerprint=plan["plan_fingerprint"],
                policy="Explicit adoption of an exploratory pilot; original producer identities retained",
            ),
        )
        return result


def _compute_run(job):
    """Opaque isolated task boundary; the parent owns progress and SQLite."""
    import os

    from ehk.micro.history import execute_history, history_measurement_protocol, measure_history

    os.environ.update(runtime_environment())
    plan, task, directory, binding = job["plan"], job["task"], Path(job["directory"]), job["binding"]
    folder = directory / "raw" / task["id"]
    folder.mkdir(parents=True, exist_ok=True)
    request = design.request(plan, task)
    freeze_manifest(folder / "request.json", request)
    raw = folder / "history.jsonl.gz"
    execution = folder / "simulation.json"
    task_binding = fingerprint(dict(task=task, plan=plan["plan_fingerprint"], binary=binding["binary_sha256"]))
    if execution.exists():
        saved = read_json(execution)
        if saved["binding"] != task_binding or sha(raw) != saved["sha256"]:
            raise ProtocolError("unfinished simulation identity changed")
        wall = saved["wall_seconds"]
    else:
        wall = execute_history(binding["binary"], request, raw, isolated=False)
        atomic_json(execution, dict(binding=task_binding, sha256=sha(raw), wall_seconds=wall))
    started = time.perf_counter()
    measured = measure_history(raw, request, binding["binary"])
    measured["summary"].update(wall_seconds=wall, measurement_seconds=time.perf_counter() - started)
    producer = deepcopy(binding)
    producer["binary"] = portable_path(binding["binary"], base=directory)
    if "source" in producer.get("inputs", {}):
        producer["inputs"]["source"] = portable_path(producer["inputs"]["source"], base=directory)
    return dict(
        summary=measured["summary"],
        indices=np.asarray(
            [[r["step"], r["ip"], r["is_index"], r["ih"]] for r in measured["trajectories"]], dtype=np.float64
        ),
        degrees=np.asarray([[r["node"], r["indegree"], r["outdegree"]] for r in measured["degrees"]], dtype=np.int64),
        raw=dict(
            format="smp-history-jsonl-gzip-v1",
            path=portable_path(raw, base=directory),
            path_base="dataset",
            sha256=sha(raw),
            bytes=raw.stat().st_size,
        ),
        provenance=dict(
            kind="formal-native-execution",
            binding=producer,
            measurement=history_measurement_protocol(),
            request_sha256=sha(folder / "request.json"),
            task_binding=task_binding,
        ),
    )


def _stored_smp_sources(store, provenances):
    """Authenticate compatible stored producers without reading raw files or a runtime."""
    sources, producer_manifests, references = [], {}, set()
    for value in store.documents.values(META):
        if not isinstance(value, dict) or "manifest" not in value or "original_sha256" not in value:
            continue
        manifest, digest = value["manifest"], value["original_sha256"]
        files = legacy.smp_source_files(manifest.get("build", {}))
        producer_manifests[digest] = manifest
        sources.append(files)
        references.add("legacy-study:" + digest)
    for provenance in provenances:
        if "binding" in provenance:
            binding = provenance["binding"]
            sources.append(legacy.smp_source_files(binding))
            references.add("native-binding:" + fingerprint(binding))
            continue
        producer = provenance.get("source_identity", {}).get("producer")
        if not isinstance(producer, dict):
            raise ProtocolError("stored observation lacks an authenticated SMP source binding")
        digest = producer.get("study_sha256")
        manifest = producer_manifests.get(digest)
        if manifest is None or fingerprint(manifest) != producer.get("study_fingerprint"):
            raise ProtocolError("stored legacy SMP source manifest is missing or changed")
    saved = store.documents.get(META, "smp-source-binding")
    if saved is not None:
        files = legacy.smp_source_files({"inputs": {"source_files": saved.get("source_files")}})
        if saved.get("source_fingerprint") != fingerprint(files):
            raise ProtocolError("frozen SMP source binding changed")
        sources.append(files)
        references.add("frozen-source:" + saved["source_fingerprint"])
    if sources and any(files != sources[0] for files in sources[1:]):
        raise ProtocolError("stored observations contain incompatible SMP source producers")
    return (sources[0] if sources else None), sorted(references)


def _bind_smp_sources(directory, store, binding, expected, references):
    """Freeze compatibility before any missing observation can be generated/committed."""
    actual = legacy.smp_source_files(binding)
    if expected is not None and actual != expected:
        raise ProtocolError("current runtime SMP source files differ from the authenticated stored producer")
    contract = dict(schema=1, source_files=actual, source_fingerprint=fingerprint(actual))
    freeze_manifest(directory / "runtime/smp-source-binding.json", contract)
    saved = store.documents.get(META, "smp-source-binding")
    if saved is not None and saved != contract:
        raise ProtocolError("refusing to replace the frozen SMP source binding")
    if saved is None:
        store.documents.put(META, "smp-source-binding", contract)
    evidence = dict(
        schema=1,
        source_fingerprint=contract["source_fingerprint"],
        current_binding_fingerprint=fingerprint(binding),
        current_binary_sha256=binding["binary_sha256"],
        compatible_stored_producers=references,
        comparison="exact actual SMP production-source hashes after path-separator normalization; transport binary may differ",
    )
    key = fingerprint(evidence)
    freeze_manifest(directory / "runtime/source-compatibility" / (key + ".json"), evidence)
    if store.documents.get(META, "smp-compatibility-" + key) is None:
        store.documents.put(META, "smp-compatibility-" + key, evidence)


def _stored_measurement_contract(store, provenances):
    """Check recorded measurement identities without importing current runtime code."""
    contracts = []
    for value in store.documents.values(META):
        if isinstance(value, dict) and "manifest" in value and "original_sha256" in value:
            manifest = value["manifest"]
            contracts.append(legacy.measurement_contract(manifest.get("measurement"), manifest.get("input_identity")))
    for provenance in provenances:
        if "measurement" in provenance:
            contracts.append(legacy.measurement_contract(provenance["measurement"]))
        else:
            producer = provenance.get("source_identity", {}).get("producer", {})
            contracts.append(legacy.measurement_contract(producer.get("measurement"), producer.get("input_identity")))
    saved = store.documents.get(META, "measurement-binding")
    if saved is not None:
        if saved.get("contract_fingerprint") != fingerprint(saved.get("contract")):
            raise ProtocolError("frozen measurement contract changed")
        contracts.append(saved["contract"])
    return legacy.merge_measurement_contracts(contracts)


def _bind_measurement_contract(directory, store, contract):
    document = dict(schema=1, contract=contract, contract_fingerprint=fingerprint(contract))
    saved = store.documents.get(META, "measurement-binding")
    if saved is not None:
        # A resumed producer may know additional canonical source proofs.  The
        # original immutable contract stays unchanged; compatibility still
        # checks every shared proof and numerical method above.
        legacy.merge_measurement_contracts([saved["contract"], contract])
        freeze_manifest(directory / "runtime/measurement-binding.json", saved)
    else:
        freeze_manifest(directory / "runtime/measurement-binding.json", document)
        store.documents.put(META, "measurement-binding", document)
    key = fingerprint(document)
    freeze_manifest(directory / "runtime/measurement-compatibility" / (key + ".json"), document)
    if store.documents.get(META, "measurement-compatibility-" + key) is None:
        store.documents.put(META, "measurement-compatibility-" + key, document)


def run(directory, *, micro_root, concurrency=4, policies=None, limit=None):
    directory = resolve_path(directory, base=Path.cwd())
    with session_lock(directory / "runtime"), interruptible():
        plan = read_plan(directory / "plan.json")
        selected = set(policies or plan["parameters"]["policies"])
        if not selected.issubset(plan["parameters"]["policies"]):
            raise ValueError("requested policy is absent from the frozen plan")
        with HistoryStore(directory) as store:
            store.bind(plan)
            existing, provenances = {}, []
            for task in plan["tasks"]:
                record = store.get(task, plan)
                if record is not None:
                    existing[task["id"]] = True
                    provenances.append(record["provenance"])
            expected_sources, source_references = _stored_smp_sources(store, provenances)
            expected_measurement = _stored_measurement_contract(store, provenances)
            tasks = [t for t in plan["tasks"] if t["policy"] in selected]
            pending = [t for t in tasks if t["id"] not in existing]
            # Completed, imported data do not require a compiler, runtime, raw reads or current source binding.
            if not pending:
                result = coverage(plan["tasks"], store.complete_ids(plan))
                return dict(**result, state="complete" if not result["missing"] else "partial", generated=0)
            if limit is not None:
                if limit < 1:
                    raise ValueError("limit must be positive")
                pending = pending[:limit]
            from ehk.micro.history import build_history_runtime, history_measurement_protocol

            binding = build_history_runtime(micro_root, directory / "runtime/native")
            actual_sources = legacy.smp_source_files(binding)
            if expected_sources is not None and actual_sources != expected_sources:
                raise ProtocolError("current runtime SMP source files differ from the authenticated stored producer")
            measurement = legacy.merge_measurement_contracts(
                [expected_measurement, legacy.measurement_contract(history_measurement_protocol())]
            )
            _bind_smp_sources(directory, store, binding, expected_sources, source_references)
            _bind_measurement_contract(directory, store, measurement)
            journal = TaskJournal(directory / "runtime/run")

            def compute(task):
                return run_isolated(_compute_run, dict(plan=plan, task=task, directory=str(directory), binding=binding))

            adapter = TaskAdapter(
                lambda t: t["id"],
                lambda t: store.get(t, plan) is not None,
                compute,
                lambda t, value: store.put(t, plan, value),
                cost_group=lambda t: (t["policy"], t["history"], t["alpha"]),
            )
            try:
                execute_tasks(
                    pending, adapter, concurrency=concurrency, executor="thread", journal=journal, progress=True
                )
            finally:
                journal.finish([t["id"] for t in pending])
            result = coverage(plan["tasks"], store.complete_ids(plan))
        return dict(**result, state="complete" if not result["missing"] else "partial", generated=len(pending))
