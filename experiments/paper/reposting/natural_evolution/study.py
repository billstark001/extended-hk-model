"""Durable preparation, collection, verification and recovery of the fixed study."""

from __future__ import annotations

import json
import os
import re
import stat
import time
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any, cast

from common.experiments.execution import TaskAdapter, execute_tasks
from common.experiments.lifecycle import TaskJournal, Workflow, interruptible, session_lock
from common.experiments.plans import freeze_manifest
from common.experiments.receipts import archive_receipt
from common.io.json import atomic_json, fingerprint, sha
from common.io.references import portable_path, resolve_path
from common.runtime.concurrency import validate_concurrency
from common.storage.documents import DocumentStore
from ehk.micro.bridge_collection import (
    assert_collection_idle,
    collect_saved_run,
    collection_client,
    native_options,
    probe_binding,
)
from experiments.paper.reposting.natural_evolution.design import (
    DEFAULT_DATASET,
    DESIGNS,
    PRIMARY_NAMESPACE,
    authenticate_task,
    code_identity,
    coordinates,
    load_manifest,
    protocol,
    reviewed_source_changes,
    scientific_manifest,
    source_selection,
)
from experiments.paper.reposting.natural_evolution.types import StudyManifest, StudyTask


def _separate(study: Path, source: Path) -> None:
    study, source = study.resolve(), source.resolve()
    if study == source or study.is_relative_to(source) or source.is_relative_to(study):
        raise ValueError("Study output and source dataset must not overlap in either direction")


def _owned_directory(study: Path, component: str) -> Path:
    """Reject directory aliases before writing locks, results or old attempts."""
    root = study.resolve()
    path = root / component
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", component) or component in (".", ".."):
        raise ValueError("Invalid owned directory component")
    if path.exists() or path.is_symlink():
        info = path.lstat()
        if path.is_symlink() or getattr(info, "st_file_attributes", 0) & getattr(
            stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400
        ):
            raise ValueError("Owned study directory cannot be an alias or junction")
    if not path.resolve().is_relative_to(root):
        raise ValueError("Owned directory escapes study")
    return path


def prepare(
    study: Path,
    *,
    data_root: Path | None = None,
    primary_database: Path,
    analysis_id: str,
    micro_root: Path,
    binary: Path | None = None,
    profile: str = "six_point",
    stop_at_contact: bool = False,
    dataset: str = DEFAULT_DATASET,
    run_root: Path | None = None,
    source_origin: str | None = None,
    primary_namespace: str = PRIMARY_NAMESPACE,
) -> StudyManifest:
    study = resolve_path(study, base=Path.cwd())
    data_root = data_root.resolve() if data_root is not None else None
    selection = source_selection(
        data_root,
        primary_database,
        analysis_id,
        dataset=dataset,
        run_root=run_root,
        source_origin=source_origin,
        primary_namespace=primary_namespace,
    )
    selected_root = Path(selection["run_root"])
    _separate(study, selected_root)
    _separate(study, primary_database.resolve())
    DESIGNS.select(profile)
    with session_lock(_owned_directory(study, "control")):
        if (study / "study.json").exists():
            raise ValueError("Study is already frozen; use collect --resume or a new directory")
        runtime = probe_binding(_owned_directory(study, "runtime"), micro_root, binary)
        options = native_options(runtime["binary"], stop_at_contact=stop_at_contact)
        selected, errors = [], []
        with DocumentStore(primary_database, readonly=True) as database:
            # One consistent read snapshot even if another study appends statistics.
            database.connection.execute("BEGIN")
            for coordinate in coordinates(profile, dataset=selection["dataset"]):
                try:
                    selected.append(
                        authenticate_task(
                            coordinate,
                            data_root,
                            database,
                            selection["analysis_id"],
                            primary_database,
                            run_root=selected_root,
                            source_origin=selection["source_origin"],
                            primary_namespace=selection["primary_namespace"],
                        )
                    )
                except (OSError, ValueError, KeyError, TypeError) as error:
                    errors.append(dict(id=coordinate["id"], error=str(error)))
                    selected.append(
                        cast(
                            StudyTask,
                            dict(
                                coordinate,
                                source=str(selected_root / coordinate["run_id"]),
                                pathway="Unknown",
                                source_fingerprint="",
                                source_files=[],
                                metadata={},
                                terminal_step=0,
                                primary_reference={},
                                preparation_status="failed",
                                preparation_error=str(error),
                            ),
                        )
                    )
        for task in selected:
            task["source"] = portable_path(task["source"], base=study)
            reference = task["primary_reference"]
            if reference:
                reference["database"] = portable_path(reference["database"], base=study)
                reference["fingerprint"] = fingerprint(
                    {key: value for key, value in reference.items() if key not in ("database", "fingerprint")}
                )
        selection["run_root"] = portable_path(selected_root, base=study)
        selection["primary_database"] = portable_path(primary_database, base=study)
        runtime["binary"] = portable_path(resolve_path(runtime["binary"], base=study / "runtime"), base=study)
        body = dict(
            path_schema=2,
            profile=profile,
            protocol=protocol(profile, options, dataset=selection["dataset"]),
            source_selection=selection,
            tasks=selected,
            runtime=runtime,
            source_sha256=code_identity(),
        )
        content = dict(schema=1, study_id=fingerprint(scientific_manifest(body)), **body)
        manifest = cast(StudyManifest, dict(content, manifest_sha256=fingerprint(content)))
        freeze_manifest(study / "study.json", manifest)
        atomic_json(
            study / "preparation.json",
            dict(
                planned=len(selected),
                authenticated=len(selected) - len(errors),
                errors=errors,
                raw_trajectories_read=True,
                raw_trajectories_decoded=False,
                endpoint_snapshots_read=True,
                source_identity="all-file SHA256 snapshot; primary recorded SHA where available, legacy size+mtime otherwise",
            ),
        )
        return manifest


def _run_directory(study: Path, task: StudyTask) -> Path:
    identifier = task["id"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", identifier) or identifier in (".", ".."):
        raise ValueError("Invalid task path component")
    parent = _owned_directory(study, "runs")
    directory = parent / identifier
    if directory.is_symlink() or not directory.resolve().is_relative_to(parent):
        raise ValueError("Run directory escapes the owned study")
    return directory


def _transport_compatibility(manifest, current, bindings):
    """Require exact, explicitly reviewed old/new hashes for changed I/O code."""
    sources_review = reviewed_source_changes(manifest["source_sha256"], current)
    previous_bindings = manifest["runtime"]["inputs"]["bindings"]
    if sources_review is None and previous_bindings == bindings:
        return None
    filename = os.environ.get("EHK_SOURCE_COMPATIBILITY")
    if not filename:
        raise ValueError(
            "Study collection source or Python binding changed; explicit reviewed source compatibility is required"
        )
    path = Path(filename).resolve()
    review = json.loads(path.read_text(encoding="utf-8-sig"))
    if review.get("schema") != 1:
        raise ValueError("Unsupported reviewed source compatibility schema")
    if previous_bindings != bindings and not any(
        row.get("reason") == "transport-only"
        and row.get("old_sha256") == previous_bindings
        and row.get("new_sha256") == bindings
        for row in review.get("binding_trees", [])
    ):
        raise ValueError("Unreviewed frozen probe Python binding change")
    return sha(path)


def _check_binding(manifest: StudyManifest, study: Path) -> None:
    actual_sources = code_identity()
    runtime = manifest["runtime"]
    resolve_path(runtime["binary"], base=study, expected_sha256=runtime["sha256"])
    # Authenticate actual local public bindings, not package version strings.
    import smp_bindings

    binding_root = Path(smp_bindings.__file__).resolve().parent
    actual = {
        p.relative_to(binding_root).as_posix(): sha(p)
        for p in sorted(binding_root.rglob("*.py"))
        if not any(part.startswith("._") or part in ("__pycache__", "__MACOSX", ".DS_Store")
                   for part in p.relative_to(binding_root).parts)
    }
    reviewed = _transport_compatibility(manifest, actual_sources, fingerprint(actual))
    if reviewed is not None:
        compatibility = dict(
            schema=1,
            purpose="explicit transport-only compatibility; original producer retained",
            original_manifest_sha256=manifest["manifest_sha256"],
            original_sources=manifest["source_sha256"],
            current_sources=actual_sources,
            original_binary_sha256=runtime["sha256"],
            current_bindings=fingerprint(actual),
            reviewed_compatibility_sha256=reviewed,
        )
        freeze_manifest(study / "control/transport-compatibility.json", compatibility)


def _source_unchanged(task: StudyTask, study: Path) -> None:
    from ehk.analysis.statistics import authenticate_source_identity
    from ehk.domain import FileIdentity, InputIdentity, parse_dataclass

    files = tuple(parse_dataclass(FileIdentity, row) for row in task["source_files"])
    content = fingerprint([(row.path, row.size, row.sha256) for row in files])
    identity = InputIdentity(
        directory=task["source"],
        files=files,
        fingerprint=task["source_fingerprint"],
        identity_method="sha256-content-v2" if content == task["source_fingerprint"] else "legacy-bridge-source",
    )
    try:
        authenticate_source_identity(identity, resolve_path(task["source"], base=study))
    except ValueError as error:
        raise ValueError("Source changed after selection: " + task["id"]) from error


_DISCOVERY_COLLECTION = dict(profile="plot", channels=["U"], scopes=["union", "pair"], products=["summaries"])
_TERMINAL_REASONS = frozenset(("analysis_horizon", "record_end", "observation_end"))


def _acquisition(manifest: StudyManifest) -> dict[str, Any] | None:
    value = manifest.get("protocol", {}).get("acquisition")
    if value is None:
        return None
    if value.get("method") != "first_union_epoch_prefix":
        raise ValueError("Unsupported native acquisition protocol")
    for key in ("initial_end", "max_epoch_age", "closure_lookahead"):
        if type(value.get(key)) is not int or value[key] < 1:
            raise ValueError("Invalid adaptive acquisition limit: " + key)
    if value["max_epoch_age"] < max(manifest["protocol"]["horizons"]):
        raise ValueError("Adaptive prefix cannot cover the frozen analysis horizons")
    return cast(dict[str, Any], value)


def _source_cap(manifest: StudyManifest, task: StudyTask) -> int:
    terminal = task["terminal_step"]
    maximum = manifest["protocol"]["max_step"]
    if type(terminal) is not int or terminal < 0 or (maximum is not None and (type(maximum) is not int or maximum < 0)):
        raise ValueError("Invalid frozen source or analysis cap")
    return terminal if maximum is None else min(terminal, maximum)


def _first_epoch(store, scope: str, limit: int) -> dict[str, Any] | None:
    rows = list(store.summaries(channel="U", scope=scope, side=None))
    if not rows:
        return None
    row = min(rows, key=lambda value: (value["start"], value["epoch"], tuple(value["group_ids"])))
    result = {key: row[key] for key in ("start", "end", "epoch", "group_ids", "reason")}
    if (
        any(type(result[key]) is not int or result[key] < 0 for key in ("start", "end", "epoch"))
        or not result["start"] <= result["end"] <= limit
        or not isinstance(result["reason"], str)
        or not result["reason"]
    ):
        raise ValueError("Invalid first native reference epoch")
    return result


def _prefix_decision(
    first_union: dict[str, Any] | None,
    first_pair: dict[str, Any] | None,
    limit: int,
    cap: int,
    acquisition: dict[str, Any],
) -> tuple[bool, int, str]:
    """Support the first union and pair independently, retaining zero-length ones."""
    references = (first_union, first_pair)
    needed = []
    closed = 0
    for first in references:
        if first is None:
            continue
        target = min(first["end"], first["start"] + acquisition["max_epoch_age"])
        natural = first["reason"] not in _TERMINAL_REASONS
        if natural or limit >= first["start"] + acquisition["max_epoch_age"]:
            needed.append(min(cap, target + acquisition["closure_lookahead"]))
            closed += int(natural)
    if len(needed) == len(references):
        return True, max(needed), "first_epochs_closed" if closed == len(references) else "epoch_windows_covered"
    if limit == cap:
        return True, cap, "no_epoch_at_cap" if all(first is None for first in references) else "source_cap"
    return False, min(cap, max(limit + 1, limit * 2)), "continue"


def _discovery_directory(study: Path, task: StudyTask) -> Path:
    return _owned_directory(_owned_directory(study, "discovery"), task["id"])


def _native_identity(manifest: StudyManifest, task: StudyTask, **extra) -> dict[str, Any]:
    return dict(
        study_id=manifest["study_id"], task_id=task["id"], source_fingerprint=task["source_fingerprint"], **extra
    )


def _validate_native(
    store,
    manifest: StudyManifest,
    task: StudyTask,
    *,
    selection: dict[str, Any],
    expected_end: int,
    identity: dict[str, Any],
) -> None:
    if store.metadata.get("user_metadata") != identity:
        raise ValueError("Native result is not bound to this study/source")
    if store.population != 500 or store.source_max_step != task["terminal_step"]:
        raise ValueError("Native population/source horizon differs from primary reference")
    expected_compatibility = manifest["protocol"].get("source_compatibility")
    if expected_compatibility is not None and store.metadata.get("source_compatibility") != expected_compatibility:
        raise ValueError("Native source compatibility differs from frozen actor-reading protocol")
    expected_metadata = task.get("metadata", {})
    if expected_metadata:
        actual_metadata = store.metadata.get("run_metadata")
        if not isinstance(actual_metadata, dict):
            raise ValueError("Native collection is missing certified run metadata")
        for key in ("UniqueName", "DynamicsType", "HKParams", "PostRetainCount", "RecsysFactoryType", "NodeCount"):
            if key in expected_metadata and actual_metadata.get(key) != expected_metadata[key]:
                raise ValueError("Native run metadata differs from certified source: " + key)
    for key in ("channels", "scopes", "products"):
        if set(store.selection[key]) != set(selection[key]):
            raise ValueError("Native collection capabilities differ from frozen protocol")
    options = store.metadata["analysis"].get("bridge_options", {})
    expected_options = manifest["protocol"]["native_options"]["bridges"]
    for key, expected_value in expected_options.items():
        if options.get(key) != expected_value:
            raise ValueError("Native bridge configuration differs from frozen protocol: " + key)
    if store.metadata["analysis"].get("group_options") != manifest["protocol"]["native_options"]["groups"]:
        raise ValueError("Native group configuration differs from frozen protocol")
    if (
        store.metadata.get("first_step") != 0
        or store.metadata.get("last_step") != expected_end
        or store.metadata.get("observations") != expected_end + 1
        or store.metadata.get("sampled") is not False
    ):
        raise ValueError("Native dense observation horizon differs from frozen protocol")


def _retire_partial(study: Path, directory: Path, label: str) -> None:
    if directory.exists() and any(directory.iterdir()):
        root = study.resolve()
        if directory.is_symlink() or not directory.resolve().is_relative_to(root):
            raise ValueError("Partial attempt is outside the owned study")
        assert_collection_idle(directory)
        retired = _owned_directory(study, "retired_attempts") / (label + "--" + str(time.time_ns()))
        retired.parent.mkdir(parents=True, exist_ok=True)
        directory.rename(retired)


def _probe_record(
    study: Path, manifest: StudyManifest, task: StudyTask, limit: int, *, verify_files: bool
) -> dict[str, Any]:
    from ehk.bridges import Reader

    directory = _owned_directory(_discovery_directory(study, task), "probe" + str(limit))
    with Reader(directory, verify_files=verify_files) as store:
        _validate_native(
            store,
            manifest,
            task,
            selection=_DISCOVERY_COLLECTION,
            expected_end=limit,
            identity=_native_identity(manifest, task, stage="discovery", collection_end=limit),
        )
        first_union, first_pair = (_first_epoch(store, scope, limit) for scope in ("union", "pair"))
        files = {
            name: dict(bytes=(directory / name).stat().st_size, mtime_ns=(directory / name).stat().st_mtime_ns)
            for name in store.metadata["files"]
        }
    return dict(
        limit=limit,
        first_union=first_union,
        first_pair=first_pair,
        metadata_sha256=sha(directory / "metadata.json"),
        files=files,
    )


def _load_discovery(study: Path, manifest: StudyManifest, task: StudyTask) -> tuple[dict[str, Any], str]:
    path = _discovery_directory(study, task) / "discovery.json"
    if path.is_symlink():
        raise ValueError("Discovery certificate cannot be an alias")
    certificate = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    acquisition = _acquisition(manifest)
    if acquisition is None:
        raise ValueError("Discovery certificate has no frozen adaptive protocol")
    cap = _source_cap(manifest, task)
    expected = _native_identity(manifest, task, schema=1, acquisition=acquisition, source_cap=cap)
    if any(certificate.get(key) != value for key, value in expected.items()):
        raise ValueError("Discovery certificate differs from frozen study/source")
    attempts = certificate.get("attempts", [])
    if not attempts:
        raise ValueError("Discovery certificate has no authenticated probes")
    limit = min(acquisition["initial_end"], cap)
    for index, attempt in enumerate(attempts):
        if attempt.get("limit") != limit:
            raise ValueError("Discovery probe sequence differs from frozen doubling protocol")
        actual = _probe_record(study, manifest, task, limit, verify_files=False)
        if actual != attempt:

            def comparable(value):
                return dict(value, files={name: row["bytes"] for name, row in value["files"].items()})

            if comparable(actual) != comparable(attempt):
                raise ValueError("Discovery probe metadata or authenticated payload stat changed")
            # A copy may round timestamps. The certificate binds metadata bytes,
            # which bind every payload SHA; rehash instead of trusting changed stats.
            _probe_record(study, manifest, task, limit, verify_files=True)
        stop, following, reason = _prefix_decision(
            attempt["first_union"], attempt["first_pair"], limit, cap, acquisition
        )
        if stop:
            if (
                index != len(attempts) - 1
                or certificate.get("collection_end") != following
                or certificate.get("reason") != reason
                or any(certificate.get(key) != attempt[key] for key in ("first_union", "first_pair"))
            ):
                raise ValueError("Discovery endpoint certificate contradicts its observed probes")
        elif index == len(attempts) - 1:
            raise ValueError("Discovery certificate stops before establishing its endpoint")
        limit = following
    return certificate, sha(path)


def _discover_prefix(
    study: Path, manifest: StudyManifest, task: StudyTask, *, client=None
) -> tuple[dict[str, Any], str]:
    acquisition = _acquisition(manifest)
    if acquisition is None:
        raise ValueError("Missing adaptive acquisition protocol")
    task_directory = _discovery_directory(study, task)
    path = task_directory / "discovery.json"
    if path.exists():
        return _load_discovery(study, manifest, task)
    cap = _source_cap(manifest, task)
    limit = min(acquisition["initial_end"], cap)
    attempts = []
    while True:
        directory = _owned_directory(task_directory, "probe" + str(limit))
        if not (directory / "metadata.json").exists():
            _retire_partial(study, directory, "discovery-" + task["id"] + "-probe" + str(limit))
            collect_saved_run(
                resolve_path(task["source"], base=study),
                directory,
                task["metadata"],
                binary=str(resolve_path(manifest["runtime"]["binary"], base=study)),
                options=manifest["protocol"]["native_options"],
                collection=_DISCOVERY_COLLECTION,
                end=limit,
                client=client,
                identity=_native_identity(manifest, task, stage="discovery", collection_end=limit),
            )
        _source_unchanged(task, study)
        attempt = _probe_record(study, manifest, task, limit, verify_files=True)
        attempts.append(attempt)
        stop, following, reason = _prefix_decision(
            attempt["first_union"], attempt["first_pair"], limit, cap, acquisition
        )
        if stop:
            certificate = _native_identity(
                manifest,
                task,
                schema=1,
                acquisition=acquisition,
                source_cap=cap,
                attempts=attempts,
                first_union=attempt["first_union"],
                first_pair=attempt["first_pair"],
                collection_end=following,
                reason=reason,
            )
            freeze_manifest(path, certificate)
            return certificate, sha(path)
        limit = following


def completion(
    study: Path, manifest: StudyManifest, task: StudyTask, *, verify_source: bool = False, verify_payloads: bool = True
) -> dict[str, Any] | None:
    from ehk.bridges import Reader

    directory = _run_directory(study, task)
    path = directory / "completion.json"
    if not path.exists():
        return None
    value = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    if (
        value.get("schema") != 1
        or value.get("study_id") != manifest["study_id"]
        or value.get("task_id") != task["id"]
        or value.get("source_fingerprint") != task["source_fingerprint"]
    ):
        raise ValueError("Completion identity differs from frozen study")
    if value.get("status") not in ("complete", "failed", "interrupted", "unavailable"):
        raise ValueError("Unknown collection completion state")
    if value.get("status") != "complete":
        if value.get("status") == "unavailable" and (
            task.get("preparation_status") != "failed" or value.get("error") != task.get("preparation_error")
        ):
            raise ValueError("Unavailable completion does not match a frozen preparation failure")
        return value
    if sha(directory / "metadata.json") != value["metadata_sha256"]:
        raise ValueError("Completed metadata changed")
    with Reader(directory, verify_files=verify_payloads) as store:
        validate_native_collection(store, manifest, task, study=study)
    if verify_source:
        _source_unchanged(task, study)
    return value


def validate_native_collection(store, manifest: StudyManifest, task: StudyTask, *, study: Path | None = None) -> None:
    """Authenticate final scientific configuration and its adaptive endpoint.

    This validator is shared by collection recovery and offline analysis. It
    reads owned discovery products only, never the original simulation volume.
    """
    acquisition = _acquisition(manifest)
    identity = _native_identity(manifest, task)
    expected_end = _source_cap(manifest, task)
    certificate = None
    if acquisition is not None:
        directory = Path(store.directory)
        study = directory.parent.parent if study is None else study.resolve()
        if directory != _run_directory(study, task):
            raise ValueError("Native result is outside its frozen task directory")
        certificate, digest = _load_discovery(study, manifest, task)
        expected_end = certificate["collection_end"]
        identity.update(collection_end=expected_end, discovery_sha256=digest)
    _validate_native(
        store,
        manifest,
        task,
        selection=manifest["protocol"]["collection"],
        expected_end=expected_end,
        identity=identity,
    )
    if certificate is not None and acquisition is not None:
        for scope in ("union", "pair"):
            actual = _first_epoch(store, scope, expected_end)
            observed = certificate["first_" + scope]
            if observed is None:
                if actual is not None:
                    raise ValueError("Final prefix invented an epoch absent from discovery")
            else:
                if actual is None or any(actual[key] != observed[key] for key in ("start", "epoch", "group_ids")):
                    raise ValueError("Final prefix changed the first discovered reference epoch")
                target = min(observed["end"], observed["start"] + acquisition["max_epoch_age"])
                if actual["end"] < target:
                    raise ValueError("Final prefix does not cover the certified analysis window")
                if (
                    observed["reason"] not in _TERMINAL_REASONS
                    and expected_end > observed["end"]
                    and (actual["end"] != observed["end"] or actual["reason"] != observed["reason"])
                ):
                    raise ValueError("Final prefix lost a naturally observed epoch closure")


def _make_completion(
    study: Path, manifest: StudyManifest, task: StudyTask, seconds: float, *, recovered: bool = False
) -> dict[str, Any]:
    from ehk.bridges import Reader

    directory = _run_directory(study, task)
    with Reader(directory) as store:
        validate_native_collection(store, manifest, task, study=study)
        files = store.metadata["files"]
        endpoint = {
            key: store.metadata["user_metadata"][key]
            for key in ("collection_end", "discovery_sha256")
            if key in store.metadata["user_metadata"]
        }
    return dict(
        schema=1,
        status="complete",
        study_id=manifest["study_id"],
        task_id=task["id"],
        source_fingerprint=task["source_fingerprint"],
        metadata_sha256=sha(directory / "metadata.json"),
        scientific_params=dict(
            alpha=task["alpha"], q=task["q"], p=task["p"], policy=task["policy"], history=task["history"]
        ),
        seconds=seconds,
        files=files,
        recovered_native_completion=recovered,
        **endpoint,
    )


def _compute_native(task: StudyTask, *, study: Path, manifest: StudyManifest) -> dict[str, Any]:
    directory = _run_directory(study, task)
    if task.get("preparation_status") == "failed":
        raise ValueError(task.get("preparation_error", "Unauthenticated source"))
    _source_unchanged(task, study)
    if (directory / "metadata.json").exists():
        # A native publication can survive interruption before Python commits.
        return _make_completion(study, manifest, task, 0.0, recovered=True)
    _retire_partial(study, directory, "final-" + task["id"])
    started = time.perf_counter()
    config = manifest["protocol"]
    with collection_client(str(resolve_path(manifest["runtime"]["binary"], base=study))) as client:
        identity = _native_identity(manifest, task)
        end = config["max_step"]
        if _acquisition(manifest) is not None:
            certificate, digest = _discover_prefix(study, manifest, task, client=client)
            end = certificate["collection_end"]
            identity.update(collection_end=end, discovery_sha256=digest)
        collect_saved_run(
            resolve_path(task["source"], base=study),
            directory,
            task["metadata"],
            binary=str(resolve_path(manifest["runtime"]["binary"], base=study)),
            options=config["native_options"],
            collection=config["collection"],
            end=end,
            identity=identity,
            client=client,
        )
    _source_unchanged(task, study)
    return _make_completion(study, manifest, task, time.perf_counter() - started)


def _compute(task: StudyTask, *, study: Path, manifest: StudyManifest) -> dict[str, Any]:
    try:
        return _compute_native(task, study=study, manifest=manifest)
    except BaseException as error:
        atomic_json(
            _run_directory(study, task) / "completion.json",
            dict(
                schema=1,
                status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                study_id=manifest["study_id"],
                task_id=task["id"],
                source_fingerprint=task["source_fingerprint"],
                error=str(error),
            ),
        )
        raise


def status(study: Path, *, verify_source: bool = False, verify_payloads: bool = False) -> dict[str, Any]:
    study = resolve_path(study, base=Path.cwd())
    manifest = load_manifest(study)
    counts: Counter[str] = Counter()
    for task in manifest["tasks"]:
        result = completion(study, manifest, task, verify_source=verify_source, verify_payloads=verify_payloads)
        state = (
            ("preparation_failed" if task.get("preparation_status") == "failed" else "missing")
            if result is None
            else result["status"]
        )
        counts[state] += 1
    return dict(study_id=manifest["study_id"], planned=len(manifest["tasks"]), **dict(counts))


def collect(
    study: Path, *, concurrency: int = 4, resume: bool = False, limit: int | None = None, skip_unavailable: bool = False
) -> dict[str, Any]:
    validate_concurrency(concurrency)
    study = resolve_path(study, base=Path.cwd())
    manifest = load_manifest(study)
    with session_lock(_owned_directory(study, "control")), interruptible():
        tasks = manifest["tasks"]
        unauthenticated = [task for task in tasks if task.get("preparation_status") == "failed"]
        if unauthenticated and not skip_unavailable:
            raise ValueError("Frozen preparation failures require explicit --skip-unavailable; review preparation.json")
        existing = [_run_directory(study, task) for task in tasks]
        if _acquisition(manifest) is not None:
            existing.extend(_discovery_directory(study, task) for task in tasks)
        if not resume and any(path.exists() and any(path.iterdir()) for path in existing):
            raise ValueError("Existing collection requires explicit --resume")
        journal = TaskJournal(study / "control/collection")

        def cached(task):
            result = completion(study, manifest, task, verify_source=True)
            return result is not None and result["status"] == "complete"

        def save(task, result):
            atomic_json(_run_directory(study, task) / "completion.json", result)

        pending = []
        for task in tasks:
            if task.get("preparation_status") == "failed":
                path = _run_directory(study, task) / "completion.json"
                value = dict(
                    schema=1,
                    status="unavailable",
                    study_id=manifest["study_id"],
                    task_id=task["id"],
                    source_fingerprint=task["source_fingerprint"],
                    error=task["preparation_error"],
                    reason="frozen_preparation_failure",
                    native_measurement_started=False,
                )
                if path.exists():
                    previous = completion(study, manifest, task)
                    if previous != value:
                        raise ValueError("Existing unavailable result differs from frozen preparation failure")
                else:
                    atomic_json(path, value)
                journal.event(task["id"], "deferred", reason="frozen_preparation_failure")
                continue
            if cached(task):
                journal.event(task["id"], "cached")
            else:
                pending.append(task)
        # Finished collections can be authenticated/read without a compiler or
        # present-day producer. Pending work still requires the exact original
        # binary and explicitly reviewed transport compatibility.
        if pending:
            _check_binding(manifest, study)
        adapter = TaskAdapter(
            identifier=lambda task: task["id"],
            cached=lambda task: False,
            compute=partial(_compute, study=study, manifest=manifest),
            save=save,
        )
        started = time.perf_counter()
        workflow = Workflow(
            {
                "collect": lambda: execute_tasks(
                    pending, adapter, concurrency=concurrency, limit=limit, journal=journal, raise_failures=True
                )
            },
            study / "control/attempt.json",
            profile=manifest["profile"],
            concurrency=concurrency,
            resume=resume,
        )
        try:
            workflow.dispatch("collect")
        finally:
            journal.finish((t["id"] for t in tasks))
        result = status(study)
        receipt_path = study / "collection_receipt.json"
        archive_receipt(receipt_path, study / "control/collection/receipts")
        atomic_json(
            receipt_path,
            dict(
                result,
                seconds=time.perf_counter() - started,
                concurrency=concurrency,
                limit=limit,
                profile=manifest["profile"],
                new_simulations=False,
            ),
        )
        return result
