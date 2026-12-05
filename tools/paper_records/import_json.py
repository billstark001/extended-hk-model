"""Explicit one-time authentication and typed import of historical observations."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path, PureWindowsPath

from common.experiments.lifecycle import session_lock
from common.experiments.plans import freeze_manifest
from common.io.json import canonical, fingerprint, read_result, sha
from common.io.references import portable_path, resolve_path
from ehk.analysis.storage import IMPORTS, StudyStore, arm_items
from ehk.domain import (
    ArmObservation,
    Binding,
    ImportProvenance,
    RawAvailability,
    StudyResult,
    Task,
    WireRecord,
    parse_binding,
    parse_dataclass,
    parse_observation,
    parse_result,
    read_plan,
)


@dataclass(kw_only=True, slots=True)
class HistoricalManifest:
    files: dict[str, str]
    source_dataset: str | None


@dataclass(kw_only=True, slots=True)
class ImportSource:
    study: Path
    manifest_path: Path | None
    manifest: HistoricalManifest | None
    authenticated: dict[str, str]


@dataclass(kw_only=True, slots=True)
class ImportTask:
    task: Task
    result: StudyResult
    path: Path
    sha256: str


@dataclass(kw_only=True, slots=True)
class ImportReceipt(WireRecord):
    schema: int
    import_id: str
    source: str
    source_manifest: str | None
    plan_fingerprint: str
    files: dict[str, str]
    tasks: int
    raw: dict[str, dict[str, RawAvailability]]
    raw_complete: bool


def _source(source: Path):
    manifest_path = source / "data/manifest.json"
    if manifest_path.is_file():
        root, study = source / "data", source / "data/study"
        wire = json.loads(manifest_path.read_text())
        manifest = HistoricalManifest(files=wire["files"], source_dataset=wire.get("source_dataset"))
    elif (source / "source_manifest.json").is_file():
        manifest_path = source / "source_manifest.json"
        root = study = source / "source"
        wire = json.loads(manifest_path.read_text())
        manifest = HistoricalManifest(files=wire["files"], source_dataset=wire.get("source"))
    else:
        return ImportSource(study=source,manifest_path=None,manifest=None,authenticated={})
    authenticated = {}
    for relative, expected in manifest.files.items():
        path = (root / relative.replace("\\", "/")).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha(path) != expected:
            raise ValueError(f"historical bundle authentication failed: {relative}")
        authenticated[str(path)] = expected
    return ImportSource(study=study,manifest_path=manifest_path,manifest=manifest,authenticated=authenticated)


def _validate_observation(observation: ArmObservation, task: Task, binding: Binding, name: str):
    expected = binding.arm_binary_sha256[name] if binding.arm_binary_sha256 is not None else binding.binary_sha256
    if observation.binary_sha256 is not None and observation.binary_sha256 != expected:
        raise ValueError(f"historical per-arm binding differs: {task.id}/{name}")
    if not expected:
        raise ValueError("historical observations require executable provenance")
    steps = [point.step for point in observation.endpoints]
    if not steps or steps != sorted(set(steps)) or observation.stopped_at != steps[-1] or observation.stop_reason != "horizon":
        raise ValueError(f"incomplete historical observation: {task.id}")
    count = task.metadata.NodeCount
    if count is None or len(observation.final_opinions) != count:
        raise ValueError("historical endpoint opinions have the wrong population size")
    previous = steps[0]
    for point in observation.endpoints:
        if point.relative_step != point.step-steps[0] or point.exposure.updates != (point.step-previous)*count:
            raise ValueError("historical observation grid or update denominator differs")
        previous = point.step
    if observation.raw_record is None:
        raise ValueError("historical task observations require raw_record")
    relative = Path(observation.raw_record)
    if relative.is_absolute() or PureWindowsPath(observation.raw_record).drive or ".." in relative.parts:
        raise ValueError("raw_record must be relative to the recorded dataset")


def _scientific_observation(value):
    return replace(value,raw_record=None,run_directory=None,binary_sha256=None,source_sha256=None,exposure_trace=None)


def _import_members(files, *, source, raw_root, anchor):
    members = {}
    for name, digest in files.items():
        path = resolve_path(name, base=anchor, expected_sha256=digest)
        if path.is_relative_to(source):
            key = "source/" + path.relative_to(source).as_posix()
        elif path.is_relative_to(raw_root):
            key = "raw/" + path.relative_to(raw_root).as_posix()
        else:
            raise ValueError("authenticated input has no declared source/raw root")
        if key in members:
            raise ValueError("duplicate authenticated import member")
        members[key] = digest
    return members


def _reuse_import(store, existing, *, identity, identity_files, plan, source, raw_root, output, count):
    """Authenticate a frozen import, including the old absolute-path ID formula."""
    if existing.source is None or existing.source.import_id is None:
        raise ValueError("import source identity is missing; use a new destination")
    previous_id = existing.source.import_id
    value = store.documents.get(IMPORTS, previous_id)
    if value is None:
        raise ValueError("frozen import receipt is missing")
    receipt = parse_dataclass(ImportReceipt, value)
    if (receipt.import_id != previous_id or receipt.plan_fingerprint != plan.plan_fingerprint
            or receipt.tasks != count or resolve_path(receipt.source, base=output) != source
            or resolve_path(existing.source.raw_root, base=output) != raw_root):
        raise ValueError("import source or raw-root mapping changed; use a new destination")
    if receipt.schema == 1:
        old_identity = fingerprint({"plan": plan.plan_fingerprint, "files": receipt.files,
                                    "raw_root": existing.source.raw_root})
        if old_identity != previous_id:
            raise ValueError("legacy import receipt identity/hash mismatch")
    elif receipt.schema != 2 or previous_id != identity:
        raise ValueError("import receipt identity or schema changed")
    members = _import_members(receipt.files, source=source, raw_root=raw_root, anchor=output)
    if members != identity_files:
        raise ValueError("authenticated import membership changed; use a new destination")
    return receipt


def import_dataset(source, output, *, raw_root=None):
    source, output = resolve_path(source, base=Path.cwd()), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("import destination must be separate from the historical source")
    origin = _source(source)
    plan = read_plan(origin.study / "plan.json")
    binding_path = origin.study / "runtime/binding.json"
    binding = parse_binding(json.loads(binding_path.read_text()))
    authenticated, manifest_files = origin.authenticated, set(origin.authenticated)
    required = [origin.study / "plan.json",binding_path]
    tasks = {task.id: task for task in plan.tasks}
    loaded = []
    recorded_root = origin.manifest.source_dataset if origin.manifest is not None else None
    effective_raw = (Path(raw_root).resolve() if raw_root is not None else
                     resolve_path(recorded_root, base=origin.manifest_path.parent)
                     if recorded_root is not None else origin.study)
    for path in sorted((origin.study / "records").glob("*.json.gz")):
        if path.name.startswith("._"):
            continue
        identifier = path.name.removesuffix(".json.gz")
        if identifier not in tasks:
            raise ValueError(f"historical record lies outside its plan: {identifier}")
        task, digest = tasks[identifier], sha(path)
        wire = read_result(path)
        if wire["task_fingerprint"] != fingerprint(task):
            raise ValueError(f"historical task fingerprint differs: {identifier}")
        result = parse_result(wire["result"])
        for stage,name,observation in arm_items(result):
            if observation.raw_record is None:
                raise ValueError("historical task observations require raw_record")
            observation.raw_record = observation.raw_record.replace("\\","/")
            if observation.exposure_trace is not None:
                observation.exposure_trace.path = observation.exposure_trace.path.replace("\\","/")
            _validate_observation(observation,task,binding,name)
            old_summary = effective_raw / observation.raw_record / "observations.json"
            if old_summary.is_file():
                recorded = parse_observation(json.loads(old_summary.read_text()))
                if _scientific_observation(recorded) != _scientific_observation(observation):
                    raise ValueError(f"raw and task summaries differ: {identifier}/{stage}/{name}")
                authenticated[str(old_summary)] = sha(old_summary)
        required.append(path)
        if sha(path) != digest:
            raise ValueError(f"historical record changed during authentication: {path}")
        authenticated[str(path)] = digest
        loaded.append(ImportTask(task=task,result=result,path=path,sha256=digest))
    if not loaded:
        raise ValueError("historical source contains no task observations")
    if origin.manifest is not None:
        for path in required:
            if str(path.resolve()) not in manifest_files:
                raise ValueError(f"historical manifest does not authenticate required source: {path}")
    for path in required:
        authenticated.setdefault(str(path),sha(path))
    identity_files = _import_members(authenticated, source=source, raw_root=effective_raw, anchor=source)
    identity = fingerprint(ImportIdentity(plan=plan.plan_fingerprint, files=identity_files))
    output.mkdir(parents=True,exist_ok=True)
    with session_lock(output / "runtime"):
        for name,digest in authenticated.items():
            if sha(name) != digest:
                raise ValueError(f"historical source changed before import commit: {name}")
        freeze_manifest(output / "plan.json",plan)
        freeze_manifest(output / "runtime/binding.json",binding)
        with StudyStore(output) as store:
            existing_tasks = [(item, store.get_task(item.task, plan)) for item in loaded]
            receipts = {}
            for item, existing in existing_tasks:
                if existing is None:
                    continue
                if existing.result != item.result:
                    raise ValueError(f"import conflicts with existing observations: {item.task.id}")
                saved = _reuse_import(store, existing, identity=identity, identity_files=identity_files,
                                     plan=plan, source=source, raw_root=effective_raw, output=output, count=len(loaded))
                receipts[saved.import_id] = saved
            if receipts:
                if len(receipts) != 1 or any(existing is None for _, existing in existing_tasks):
                    raise ValueError("partial or mixed import identity; use a new destination")
                # No document, receipt or timestamp is rewritten on resume.
                return next(iter(receipts.values()))
            for item in loaded:
                store.put_task(item.task,item.result,plan=plan,binding=binding,
                    source=ImportProvenance(import_id=identity,path=portable_path(item.path, base=output),
                                           sha256=item.sha256,raw_root=portable_path(effective_raw, base=output)))
            raw_states = {item.task.id: store.get_task(item.task,plan).raw for item in loaded}
            receipt = ImportReceipt(schema=2,import_id=identity,source=portable_path(source, base=output),
                source_manifest=portable_path(origin.manifest_path, base=output) if origin.manifest_path else None,
                plan_fingerprint=plan.plan_fingerprint,
                files={portable_path(name, base=output): digest for name, digest in authenticated.items()},tasks=len(loaded),raw=raw_states,
                raw_complete=all(value.status=="complete" for states in raw_states.values() for value in states.values()))
            store.documents.put(IMPORTS,identity,receipt)
        return receipt


@dataclass(kw_only=True, slots=True)
class ImportIdentity:
    plan: str
    files: dict[str,str]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--raw-root",type=Path)
    args=parser.parse_args(argv)
    receipt=import_dataset(args.source,args.output,raw_root=args.raw_root)
    print(canonical(ImportSummary(import_id=receipt.import_id,tasks=receipt.tasks,raw_complete=receipt.raw_complete)))


@dataclass(kw_only=True,slots=True)
class ImportSummary:
    import_id: str
    tasks: int
    raw_complete: bool


if __name__=="__main__":
    main()
