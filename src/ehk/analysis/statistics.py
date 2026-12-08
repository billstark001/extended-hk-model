"""Recoverable typed analysis with immutable protocol and raw-source identities."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable

from common.experiments.execution import TaskAdapter, execute_tasks
from common.experiments.lifecycle import TaskJournal, Workflow, interruptible, session_lock
from common.experiments.plans import freeze_plan
from common.io.json import canonical, fingerprint, sha
from common.io.references import portable_path
from common.runtime.concurrency import validate_concurrency
from ehk.analysis.models import (
    AnalysisIdentity,
    AnalysisJob,
    AnalysisOptions,
    AnalysisOutcome,
    AnalysisPlan,
    AnalysisProtocol,
    AnalysisSelection,
    AnalysisTask,
    ProbeIdentity,
)
from ehk.analysis.records import ScenarioStatistics, StatisticsStore
from ehk.analysis.sqlite_repairs import authenticated_replacements, normalize_repaired_files
from ehk.domain import FileIdentity, InputIdentity
from ehk.metrics.protocol import METRIC_REVISION, metric_protocol


def source_identity(directory) -> InputIdentity:
    """Authenticate raw content independently of its mount point and timestamps."""
    directory = Path(directory)
    files = []
    if directory.is_dir():
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.name.endswith((".log", "-shm")) or path.name.startswith("."):
                continue
            if any(part.startswith("._") or part in ("__MACOSX", ".DS_Store")
                   for part in path.relative_to(directory).parts):
                continue
            if path.name in ("session.lock", "active.lock", "job.lock", "logfile.log"):
                continue
            info = path.stat()
            if path.name.endswith("-wal") and info.st_size == 0:
                continue
            content_hash = sha(path)
            files.append(FileIdentity(path=path.relative_to(directory).as_posix(), size=info.st_size, mtime_ns=info.st_mtime_ns, sha256=content_hash))
    files = normalize_repaired_files(directory, files)
    identity = [(item.path, item.size, item.sha256) for item in files]
    return InputIdentity(directory=str(directory.resolve()), files=tuple(files), fingerprint=fingerprint(identity),
                          identity_method="sha256-content-v2; directory and mtime_ns are provenance only")


def authenticate_source_identity(recorded: InputIdentity, directory) -> InputIdentity:
    """Authenticate an old or current identity without rewriting its provenance.

    Legacy un-hashed bulk files retain their original size/mtime check. Only a
    separately verified copy receipt may supply their missing content hashes;
    a path map alone is never evidence of equal file content.
    """
    current = source_identity(directory)
    before = {item.path: item for item in recorded.files}
    after = {item.path: item for item in current.files}
    if len(before) != len(recorded.files):
        raise ValueError("duplicate raw source member")
    if recorded.identity_method.startswith("sha256-content-v2") and recorded.fingerprint != fingerprint(
            [(item.path, item.size, item.sha256) for item in recorded.files]):
        raise ValueError("recorded raw source content identity is inconsistent")
    replacements = authenticated_replacements(directory, before)
    redundant_wals = {name + "-wal" for name in replacements}
    if before.keys() - redundant_wals != after.keys():
        raise ValueError("raw source file set changed")
    receipt_path = os.environ.get("EHK_CONTENT_RECEIPT")
    proof = None
    if receipt_path:
        receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8-sig"))
        if receipt.get("schema") != "ehk-content-crosswalk/v1":
            raise ValueError("unsupported raw-content copy receipt")
        proof = receipt.get("identities", {}).get(recorded.fingerprint)
        if proof is not None and proof.get("legacy_descriptor_sha256") != fingerprint(recorded.files):
            raise ValueError("raw-content receipt does not authenticate the recorded descriptor")
    for name, original in before.items():
        if name in redundant_wals or name in replacements:
            continue
        observed = after[name]
        if observed.size != original.size:
            raise ValueError(f"raw source size changed: {name}")
        expected = original.sha256
        if expected is None and proof is not None:
            item = proof.get("files", {}).get(name, {})
            if item.get("size") != original.size or not item.get("sha256"):
                raise ValueError(f"raw-content receipt is incomplete: {name}")
            expected = item["sha256"]
        if expected is not None:
            if observed.sha256 != expected:
                raise ValueError(f"raw source SHA256 changed: {name}")
        elif observed.mtime_ns != original.mtime_ns:
            raise ValueError(f"legacy raw source timestamp changed without a content copy receipt: {name}")
    if (not replacements and recorded.identity_method.startswith("sha256-content-v2")
            and current.fingerprint != recorded.fingerprint):
        raise ValueError("raw source content identity changed")
    return current


def analysis_protocol(options: AnalysisOptions | None = None) -> AnalysisProtocol:
    import smp_bindings

    options = options or AnalysisOptions()
    root = Path(__file__).resolve().parents[3]
    sources = [root / name for name in (
        "src/ehk/metrics/protocol.py", "src/ehk/metrics/polarization.py", "src/ehk/metrics/homophily.py",
        "src/ehk/metrics/state.py", "src/ehk/metrics/density.py", "src/ehk/metrics/evaluation.py",
        "src/ehk/metrics/trajectory.py", "src/ehk/micro/observables.py", "src/ehk/domain.py",
        "src/ehk/analysis/tasks.py", "src/ehk/analysis/models.py",
        "src/common/numerics/adaptive.py", "src/common/numerics/arrays.py", "src/common/numerics/kde.py",
        "src/common/pipeline.py", "src/ehk/analysis/statistics.py", "src/ehk/analysis/records.py",
        "src/common/storage/documents.py",
        "src/common/storage/sqlite_lifecycle.py", "src/ehk/analysis/sqlite_repairs.py",
    )]
    versions = {"python": sys.version.split()[0]}
    for package in ("numpy", "scipy", "networkx", "igraph", "leidenalg"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "unavailable"
    binding_root = Path(smp_bindings.__file__).resolve().parent
    native_probe = None
    if options.first_passage is not None:
        from common.settings import register_path
        binary = (Path(options.probe_binary).expanduser().resolve() if options.probe_binary is not None
                  else register_path("SMP_PROBE_BINARY", "../social-media-models/smp-probe").resolve())
        native_probe = ProbeIdentity(str(binary), sha(binary))
    return AnalysisProtocol(
        metrics=metric_protocol(endpoint_complement=options.endpoint_complement),
        endpoint_complement=options.endpoint_complement, common_statistics=options.common_statistics,
        metric_revision=options.metric_revision, metadata_source=options.metadata_source,
        first_passage=options.first_passage, opinion_peak_distance=options.opinion_peak_distance,
        leiden_seed=options.leiden_seed, community_partition="leiden-directed-modularity-v1",
        triad_count="directed-transitive-two-paths-v1",
        active_threshold=options.active_threshold, min_inactive_value=options.min_inactive_value,
        extra_statistics=options.extra_statistics, skip_existing=options.skip_existing,
        analysis_sources={path.relative_to(root).as_posix(): sha(path) for path in sources},
        binding_sources={path.name: sha(path) for path in sorted(binding_root.glob("*.py"))
                         if not path.name.startswith("._")},
        versions=versions, native_probe=native_probe,
    )


@dataclass(frozen=True)
class StatisticsCompute:
    getter: Callable
    scenario_path: str
    origin: str

    def __call__(self, job: AnalysisJob):
        return self.getter(job.metadata, self.scenario_path, self.origin, job.previous)


class StatisticsAdapter(TaskAdapter):
    def __init__(self, store, getter, scenario_path, origin, analysis_id, mode, protocol, ignore_existing, is_complete=None):
        self.store, self.analysis_id, self.mode, self.protocol = store, analysis_id, mode, protocol
        super().__init__(
            lambda task: task.id,
            lambda task: (task.previous is not None and task.previous.complete and not task.previous.stale
                          and (ignore_existing or (is_complete is not None and is_complete(task.previous)))),
            StatisticsCompute(getter, scenario_path, origin), self.persist,
        )

    def persist(self, job: AnalysisJob, result: ScenarioStatistics | None):
        if result is None:
            return False
        source = source_identity(job.source.directory)
        if source.fingerprint != job.source.fingerprint:
            raise RuntimeError(f"raw inputs changed during analysis: {job.id}")
        result.metric_revision = METRIC_REVISION
        result.task_fingerprint = job.task_fingerprint
        result.complete, result.stale = True, False
        self.store.put(result, analysis_id=self.analysis_id, mode=self.mode,
                       metadata=result.metadata or job.metadata, protocol=self.protocol, source=source)
        return True


def analyze_statistics(getter, scenario_base_path, stats_db_path, origin, scenarios, *, mode,
                       protocol: AnalysisOptions | None = None, ignore_exist=True, is_complete=None,
                       concurrency=1, force=False) -> AnalysisOutcome:
    validate_concurrency(concurrency)
    protocol = analysis_protocol(protocol)
    identity_protocol = protocol
    if protocol.native_probe is not None:
        identity_protocol = replace(protocol, native_probe=replace(protocol.native_probe, path="<content-addressed>"))
    analysis_id = fingerprint(AnalysisIdentity(mode, identity_protocol))
    tasks = tuple(AnalysisTask(metadata.UniqueName, metadata) for metadata in scenarios)
    database = Path(stats_db_path).resolve()
    control = database.parent / "runtime" / fingerprint(
        AnalysisSelection(database.name, origin, mode, analysis_id, fingerprint(tasks)))[:20]
    with session_lock(control), interruptible():
        workflow = Workflow({}, control / "attempt.json")
        plan = AnalysisPlan(mode, portable_path(scenario_base_path, base=control), analysis_id, identity_protocol, tasks)
        # Both generic framework adapters below are JSON file write boundaries.
        workflow.stages["plan"] = lambda: freeze_plan(control / "plan.json", json.loads(canonical(plan)))
        workflow.dispatch("plan")
        journal = TaskJournal(control)
        state = "complete"
        try:
            with StatisticsStore(database) as store:
                jobs = []
                for task in tasks:
                    source = source_identity(Path(scenario_base_path) / task.id)
                    task_fingerprint = fingerprint((task.metadata, source.fingerprint))
                    previous = store.get(task.id, origin, analysis_id)
                    if previous is not None and previous.task_fingerprint != task_fingerprint:
                        store.invalidate(task.id, origin, analysis_id,
                                         reason="raw input or requested metadata identity changed", current_source=source)
                        previous = None
                    elif previous is not None and force:
                        store.invalidate(task.id, origin, analysis_id,
                                         reason="forced recomputation pending", current_source=source)
                    jobs.append(AnalysisJob(task.id, task.metadata, previous, source, task_fingerprint))
                adapter = StatisticsAdapter(store, getter, scenario_base_path, origin, analysis_id,
                                            mode, protocol, ignore_exist, is_complete)
                def execute():
                    execute_tasks(jobs, adapter, concurrency=concurrency, executor="process",
                                  journal=journal, raise_failures=False, force=force)
                    return AnalysisOutcome.from_journal(
                        journal.finish(task.id for task in tasks), analysis_id, database)
                workflow.stages["analyze"] = execute
                return workflow.dispatch("analyze")
        except BaseException as error:
            state = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            raise
        finally:
            journal.finish((task.id for task in tasks), state)
