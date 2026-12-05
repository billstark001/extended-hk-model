"""Compare saved continuous I_w tendencies with separately measured P/E histories.

The primary statistics database is read-only. This command measures no I_w and
does not treat P/E threshold order as a true label for continuous tendencies.
Completed P/E histories and their source identities resume from a separate
SQLite document store. Selection is explicit, including the source batch.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path, PureWindowsPath

import smp_bindings
from smp_bindings import RawSimulationRecord
from smp_bindings.domain import ProbeResponse, parse_dataclass
from smp_bindings.probe import FrozenSimulationState, run_probe_jobs

from common.io.json import canonical, fingerprint, sha
from common.io.references import portable_path, resolve_path
from common.runtime.concurrency import parse_concurrency, validate_concurrency
from common.storage.documents import DocumentStore
from ehk.analysis.locations import resolve_statistics_databases
from ehk.analysis.records import StatisticsStore
from ehk.analysis.statistics import source_identity
from ehk.domain import InputIdentity, ScenarioMetadata
from ehk.metrics.pathway import EXCESS_THRESHOLD, OBSERVATION_INTERVAL, SEPARATION_THRESHOLD, first_passage
from ehk.metrics.protocol import METRIC_REVISION, metric_protocol
from experiments.paper.validation.pathway_metrics.primary_sources import PRIMARY_READER_SOURCES, primary_database_paths

NAMESPACE = "ehk-iw-pe-comparison-v1"
PLAN_NAMESPACE = "ehk-iw-pe-comparison-plans-v1"


@dataclass(frozen=True)
class RunIdentity:
    origin: str
    name: str


@dataclass(frozen=True)
class ComparisonProtocol:
    schema: int
    observation_interval: int
    include_terminal: bool
    separation_threshold: float
    excess_threshold: float
    input_reader: str
    inline_batch_size: int
    interpretation: str
    probe_binary: str
    probe_sha256: str
    source_sha256: dict[str, str]


@dataclass(frozen=True)
class PrimaryReference:
    identity: RunIdentity
    analysis_id: str
    database: str
    source_fingerprint: str
    raw_directory: str
    metadata: ScenarioMetadata
    metadata_provenance: str | None
    rng_provenance: str | None
    terminal_step: int
    I_w: float
    endpoint_complement: bool
    metric_revision: int
    terminal_I_p: float
    terminal_I_s: float
    terminal_I_h: float
    opinion_peaks: int | None
    reference_schema: int = 1
    source_identity: InputIdentity | None = None
    recorded_source_fingerprint: str | None = None

    def __json__(self):
        value = {item.name: getattr(self, item.name) for item in fields(self)}
        if self.reference_schema == 1:
            value.pop("reference_schema")
        if self.source_identity is None:
            value.pop("source_identity")
        if self.recorded_source_fingerprint is None:
            value.pop("recorded_source_fingerprint")
        return value

    def __wire__(self, *, preserve_arrays=False):
        return self.__json__()


@dataclass(frozen=True)
class Observation:
    step: int
    P: float
    E: float
    C_edge: float
    C_pair: float


@dataclass(frozen=True)
class EventReaderEvidence:
    tables: dict[str, str]
    copied_events: int
    copied_rewiring_bodies: int
    body_header_actor_disagreements: int | None
    copy_seconds: float
    index_seconds: float


@dataclass(frozen=True)
class ComparisonResult:
    schema: int
    state: str
    protocol_id: str
    primary: PrimaryReference
    observations: tuple[Observation, ...]
    observed_order: str | None
    separation_step: int | None
    segregation_step: int | None
    elapsed_seconds: float
    error: str | None = None
    verified_graph_snapshots: tuple[int, ...] = ()
    event_reader: EventReaderEvidence | None = None
    execution: dict | None = None


def make_protocol(binary: Path, *, base=None) -> ComparisonProtocol:
    binding = Path(smp_bindings.__file__).resolve().parent
    root = Path(__file__).resolve().parents[4]
    files = [Path(__file__), root / "src/ehk/metrics/pathway.py", root / "src/ehk/analysis/statistics.py"]
    files.extend(root / name for name in PRIMARY_READER_SOURCES)
    files.extend(
        binding / name
        for name in (
            "record.py",
            "probe.py",
            "domain.py",
            "model_state.py",
            "events_db.py",
            "trajectory.py",
            "process.py",
        )
    )
    return ComparisonProtocol(
        2,
        OBSERVATION_INTERVAL,
        True,
        SEPARATION_THRESHOLD,
        EXCESS_THRESHOLD,
        "RawSimulationRecord opinions and graph replay use events.agent_id, matching primary I_w; a memory-only backup indexes events(type,step,id); every stored graph is checked against sequential replay; bounded inline_f64 states enter the unchanged native pathway evaluator.",
        16,
        "Continuous I_w and P/E observations describe different aspects of the same saved trajectory; observed threshold order is a separate diagnostic, not tendency ground truth.",
        portable_path(binary, base=base or root),
        sha(binary),
        {
            (
                "model/" + path.resolve().relative_to(root).as_posix()
                if path.resolve().is_relative_to(root)
                else "smp/smp_bindings/" + path.name
            ): sha(path)
            for path in files
        },
    )


def current_source_path(key):
    from experiments.paper.validation.pathway_metrics.alignment.portability import source_key

    key = source_key(key)
    if key.startswith("model/"):
        return Path(__file__).resolve().parents[4] / key[len("model/") :]
    if key.startswith("smp/smp_bindings/"):
        return Path(smp_bindings.__file__).resolve().parent / key[len("smp/smp_bindings/") :]
    raise ValueError("unknown pathway collector source repository")


def protocol_identity(protocol):
    value = asdict(protocol) if isinstance(protocol, ComparisonProtocol) else dict(protocol)
    if value["schema"] >= 2:
        value.pop("probe_binary")
    return value


def protocol_digest(protocol):
    return fingerprint(protocol_identity(protocol))


def comparison_source_key(value):
    """Name explicitly recorded collector renames without changing their hashes."""
    from experiments.paper.validation.pathway_metrics.alignment.portability import source_key

    name = source_key(value)
    old_prefix = "model/experiments/paper/pathway_metrics/"
    if name.startswith(old_prefix):
        name = "model/experiments/paper/validation/pathway_metrics/" + name[len(old_prefix) :]
    if name == "model/experiments/paper/pathway_index/cutoff_validation.py":
        name = "model/experiments/paper/validation/pathway_metrics/collection.py"
    return name


def validate_protocol(recorded, *, base):
    """Authenticate locations separately from every scientific/probe/source field."""
    from experiments.paper.validation.pathway_metrics.alignment.portability import compatible_source_hashes

    if recorded.schema not in (1, 2):
        raise ValueError("unsupported pathway comparison protocol schema")
    current = make_protocol(resolve_path(recorded.probe_binary, base=base), base=base)
    old, new = asdict(recorded), asdict(current)
    old_sources, new_sources = old.pop("source_sha256"), new.pop("source_sha256")
    for value in (old, new):
        value.pop("schema")
        value.pop("probe_binary")
    if old != new:
        raise ValueError("collector, reader, measurement core or probe changed; use a new protocol/study")

    return compatible_source_hashes({comparison_source_key(k): v for k, v in old_sources.items()}, new_sources)


def primary_identity(reference):
    value = json.loads(canonical(reference))
    if isinstance(value, dict) and value.get("reference_schema", 1) >= 2:
        value.pop("database", None)
        value.pop("raw_directory", None)
        if value.get("source_identity") is not None:
            value["source_identity"].pop("directory", None)
            for item in value["source_identity"]["files"]:
                item.pop("mtime_ns", None)
    return value


def primary_digest(reference):
    return fingerprint(primary_identity(reference))


def load_selection(path: Path) -> list[RunIdentity]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != 1 or not isinstance(value.get("tasks"), list):
        raise ValueError("selection requires schema=1 and tasks=[{origin,name}, ...]")
    tasks = [RunIdentity(**{key: task[key] for key in ("origin", "name")}) for task in value["tasks"]]
    if not tasks or any(not task.origin or not task.name for task in tasks):
        raise ValueError("selection identities must be nonempty")
    if len(set(tasks)) != len(tasks):
        raise ValueError("duplicate (origin,name) in selection")
    return tasks


def load_primary(
    database, analysis_id: str, tasks: list[RunIdentity], *, base=None, reference_schema=1, legacy_databases=None
) -> list[PrimaryReference]:
    selected = {}
    base = Path(base or Path.cwd()).resolve()
    original = (
        ([database] if isinstance(database, (str, Path)) else list(database))
        if database is not None
        else list(resolve_statistics_databases())
    )
    paths = resolve_statistics_databases([resolve_path(value, base=base) for value in original])
    labels = original if legacy_databases is None else legacy_databases
    for locator, path in zip(labels, paths, strict=True):
        with StatisticsStore(path, readonly=True) as store:
            store.documents.connection.execute("BEGIN")
            for identity in tasks:
                row = store.get(identity.name, identity.origin, analysis_id)
                if row is not None:
                    if identity in selected:
                        raise ValueError(f"duplicate source identities in primary statistics selection: {identity}")
                    selected[identity] = (path.resolve(), row, str(locator))
    records = []
    for identity in tasks:
        path, row, locator = selected.get(identity, (None, None, None))
        if row is None or not row.complete or row.stale:
            raise ValueError(f"missing or incomplete primary statistics: {identity}")
        if (
            row.mode != "gradation"
            or row.metric_revision != METRIC_REVISION
            or row.protocol is None
            or row.protocol.metrics != metric_protocol(endpoint_complement=True)
            or row.endpoint_complement is not True
        ):
            raise ValueError(f"primary statistics do not use the adopted completed-index protocol: {identity}")
        if row.metadata is None or row.source is None or row.step is None:
            raise ValueError(f"primary statistics lack metadata/source/terminal step: {identity}")
        if row.pathway_integral is None or not math.isfinite(row.pathway_integral):
            raise ValueError(f"primary I_w is nonfinite: {identity}")
        raw = resolve_path(row.source.directory, base=path.parent)

        def absolute(value):
            return Path(value).is_absolute() or PureWindowsPath(value).is_absolute()

        database_locator = (
            (locator if absolute(locator) else str(path)) if reference_schema == 1 else portable_path(path, base=base)
        )
        raw_locator = (
            (row.source.directory if absolute(row.source.directory) else str(raw))
            if reference_schema == 1
            else portable_path(raw, base=base)
        )
        source = row.source
        if reference_schema >= 2:
            from ehk.analysis.statistics import authenticate_source_identity

            source = authenticate_source_identity(row.source, raw)
        records.append(
            PrimaryReference(
                identity,
                analysis_id,
                database_locator,
                source.fingerprint,
                raw_locator,
                row.metadata,
                row.metadata_provenance,
                row.rng_provenance,
                row.step,
                row.pathway_integral,
                True,
                row.metric_revision,
                float(row.p_index[-1]),
                float(row.g_index[-1]),
                float(row.h_index[-1]),
                row.last_opinion_peak_count,
                reference_schema,
                replace(source, directory=raw_locator) if reference_schema >= 2 else None,
                row.source.fingerprint if reference_schema >= 2 else None,
            )
        )
    if any(row.protocol != next(iter(selected.values()))[1].protocol for _, row, _ in selected.values()):
        raise ValueError("incompatible recorded analysis protocols in primary statistics selection")
    return records


def result_key(protocol_id: str, reference: PrimaryReference) -> str:
    return fingerprint((protocol_id, primary_identity(reference)))


def verify_reference_source(reference: PrimaryReference, *, base):
    from ehk.analysis.statistics import authenticate_source_identity

    directory = resolve_path(reference.raw_directory, base=base)
    if source_identity(directory).fingerprint == reference.source_fingerprint:
        return True
    recorded = reference.source_identity
    if recorded is None:
        with StatisticsStore(resolve_path(reference.database, base=base), readonly=True) as store:
            row = store.get(reference.identity.name, reference.identity.origin, reference.analysis_id)
        if row is None or row.source is None:
            return False
        recorded = row.source
    if recorded.fingerprint != reference.source_fingerprint:
        return False
    authenticate_source_identity(recorded, directory)
    return True


def verify_graph_snapshots(record: RawSimulationRecord) -> tuple[int, ...]:
    """Verify header-authoritative event replay against every saved graph.

    Some historical bodies have a subsequently added DEFAULT 0 actor column.
    The established Python reader uses the event header, as did primary I_w.
    Exact snapshot agreement is required before using that recorded event stream.
    """
    graph = record._load_graph(0)
    previous = 0
    checked = []
    for step in sorted(record.graph_paths):
        if step:
            record._advance_graph(graph, previous, step)
        saved = record._load_graph(step)
        if set(graph.edges()) != set(saved.edges()) or set(graph.nodes()) != set(saved.nodes()):
            raise ValueError(f"event-header graph replay differs from saved graph at step {step}")
        checked.append(step)
        previous = step
    return tuple(checked)


def index_events_in_memory(record: RawSimulationRecord) -> EventReaderEvidence:
    """Accelerate old unindexed logs without writing to their source database."""
    if record.events_db is None:
        raise ValueError("raw event reader is not open")
    memory = sqlite3.connect(":memory:")
    try:
        started = time.monotonic()
        record.events_db.backup(memory)
        copied = time.monotonic()
        memory.execute("CREATE INDEX IF NOT EXISTS ehk_pe_replay_events ON events(type,step,id)")
        indexed = time.monotonic()
        tables = dict(
            memory.execute(
                "SELECT name,sql FROM sqlite_master WHERE type='table' AND name IN ('events','rewiring_events')"
            )
        )
        events = memory.execute("SELECT count(*) FROM events").fetchone()[0]
        bodies = memory.execute("SELECT count(*) FROM rewiring_events").fetchone()[0]
        columns = {row[1] for row in memory.execute("PRAGMA table_info(rewiring_events)")}
        disagreements = (
            memory.execute(
                "SELECT count(*) FROM events e JOIN rewiring_events r ON r.event_id=e.id WHERE e.agent_id!=r.agent_id"
            ).fetchone()[0]
            if "agent_id" in columns
            else None
        )
        evidence = EventReaderEvidence(tables, events, bodies, disagreements, copied - started, indexed - copied)
    except BaseException:
        memory.close()
        raise
    record.events_db.close()
    record.events_db = memory
    return evidence


def inline_requests(record: RawSimulationRecord, steps: list[int], protocol: ComparisonProtocol):
    """Stream detached wire states; never retain all reconstructed graphs."""
    batch = []
    for step, graph in record.iter_graphs(steps):
        # to_wire detaches adjacency before iter_graphs advances its graph.
        batch.append(FrozenSimulationState(step, graph, record.opinions[step], {}).to_wire())
        if len(batch) == protocol.inline_batch_size:
            yield {
                "dynamics_type": "HK",
                "measurements": ["pathway"],
                "epsilon": record.metadata.HKParams.Tolerance,
                "states": batch,
            }
            batch = []
    if batch:
        yield {
            "dynamics_type": "HK",
            "measurements": ["pathway"],
            "epsilon": record.metadata.HKParams.Tolerance,
            "states": batch,
        }


def measure(
    reference: PrimaryReference, protocol: ComparisonProtocol, protocol_id: str, *, base=None
) -> ComparisonResult:
    started = time.monotonic()
    try:
        base = Path(base or Path.cwd()).resolve()
        directory = resolve_path(reference.raw_directory, base=base)
        before = source_identity(directory)
        if not verify_reference_source(reference, base=base):
            raise ValueError("raw source identity differs from the primary I_w source")
        steps = [*range(0, reference.terminal_step, protocol.observation_interval), reference.terminal_step]
        points = []
        with RawSimulationRecord(str(directory.parent), reference.metadata) as record:
            if record.max_step != reference.terminal_step:
                raise ValueError("raw terminal step differs from primary statistics")
            event_reader = index_events_in_memory(record)
            snapshots = verify_graph_snapshots(record)
            requests = inline_requests(record, steps, protocol)
            for response in run_probe_jobs(requests, binary_path=resolve_path(protocol.probe_binary, base=base)):
                measured = parse_dataclass(ProbeResponse, response)
                for state in measured.results:
                    value = state.pathway
                    if value is None:
                        raise ValueError(f"missing pathway measurement at step {state.step}")
                    values = (
                        value.separation,
                        value.excess_concordance,
                        value.edge_concordance,
                        value.pair_concordance,
                    )
                    if any(item is None or not math.isfinite(item) for item in values):
                        raise ValueError(f"nonfinite pathway measurement at step {state.step}")
                    points.append(Observation(state.step, *values))
        if [point.step for point in points] != steps:
            raise ValueError("probe did not return the exact requested observation grid")
        passage = first_passage((point.step, point.P, point.E) for point in points)
        if source_identity(directory) != before:
            raise ValueError("raw source changed during P/E measurement")
        actual = make_protocol(resolve_path(protocol.probe_binary, base=base), base=base)
        execution = {
            "protocol_id": protocol_digest(actual),
            "source_sha256": actual.source_sha256,
            "reviewed_source_compatibility_sha256": validate_protocol(protocol, base=base),
        }
        return ComparisonResult(
            2 if reference.reference_schema >= 2 else 1,
            "complete",
            protocol_id,
            reference,
            tuple(points),
            passage.label,
            passage.separation_step,
            passage.segregation_step,
            time.monotonic() - started,
            verified_graph_snapshots=snapshots,
            event_reader=event_reader,
            execution=execution,
        )
    except Exception as error:
        return ComparisonResult(
            2 if reference.reference_schema >= 2 else 1,
            "failed",
            protocol_id,
            reference,
            (),
            None,
            None,
            None,
            time.monotonic() - started,
            f"{type(error).__name__}: {error}",
        )


def analyze(
    database,
    analysis_id,
    selection,
    output_db,
    probe,
    *,
    concurrency=2,
    limit=None,
    base=None,
    frozen_protocol=None,
    reference_schema=2,
    legacy_databases=None,
):
    validate_concurrency(concurrency)
    base = Path(base or Path.cwd()).resolve()
    original = (
        ([database] if isinstance(database, (str, Path)) else list(database))
        if database is not None
        else list(resolve_statistics_databases())
    )
    databases = resolve_statistics_databases([resolve_path(value, base=base) for value in original])
    selection, output_db, probe = (resolve_path(path, base=base) for path in (selection, output_db, probe))
    if output_db in {path.resolve() for path in databases}:
        raise ValueError("comparison output must be separate from the read-only primary database")
    if limit is not None and limit < 1:
        raise ValueError("concurrency and limit must be positive")
    tasks = load_selection(selection)
    references = load_primary(
        original, analysis_id, tasks, base=base, reference_schema=reference_schema, legacy_databases=legacy_databases
    )
    if reference_schema >= 2:
        references = [
            replace(
                ref,
                database=portable_path(resolve_path(ref.database, base=base), base=output_db.parent),
                raw_directory=portable_path(resolve_path(ref.raw_directory, base=base), base=output_db.parent),
                source_identity=replace(ref.source_identity,
                    directory=portable_path(resolve_path(ref.raw_directory, base=base), base=output_db.parent))
                    if ref.source_identity is not None else None,
            )
            for ref in references
        ]
    protocol = frozen_protocol or make_protocol(probe, base=output_db.parent)
    if frozen_protocol is not None:
        validate_protocol(frozen_protocol, base=base)
    runtime_protocol = replace(protocol, probe_binary=str(probe))
    protocol_id = protocol_digest(protocol)
    plan_id = fingerprint((analysis_id, tasks, protocol_id))
    started = time.monotonic()
    completed = failed = cached = 0
    with DocumentStore(output_db) as store:
        plan = {
            "schema": 3,
            "primary_databases": primary_database_paths(databases, base=output_db.parent),
            "analysis_id": analysis_id,
            "selection": portable_path(selection, base=output_db.parent),
            "selection_sha256": sha(selection),
            "tasks": tasks,
            "protocol_id": protocol_id,
            "protocol": protocol,
        }
        previous_plan = store.get(PLAN_NAMESPACE, plan_id)
        if previous_plan is None:
            store.put(PLAN_NAMESPACE, plan_id, plan)
        elif (
            previous_plan.get("analysis_id") != analysis_id
            or previous_plan.get("protocol_id") != protocol_id
            or canonical(previous_plan.get("tasks")) != canonical(tasks)
        ):
            raise ValueError("frozen comparison collection plan changed")
        jobs = []
        for reference in references:
            previous = store.get(NAMESPACE, result_key(protocol_id, reference))
            if previous is not None and previous["state"] == "complete":
                if not verify_reference_source(reference, base=output_db.parent):
                    raise ValueError(f"raw source changed since cached result: {reference.identity}")
                cached += 1
            else:
                jobs.append(reference)
        selected = jobs if limit is None else jobs[:limit]
        print(
            canonical(
                {
                    "event": "plan",
                    "plan_id": plan_id,
                    "protocol_id": protocol_id,
                    "planned": len(references),
                    "cached": cached,
                    "selected": len(selected),
                }
            ),
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=concurrency) as pool:
            futures = {
                pool.submit(measure, reference, runtime_protocol, protocol_id, base=output_db.parent): reference
                for reference in selected
            }
            for future in as_completed(futures):
                result = future.result()
                store.put(NAMESPACE, result_key(protocol_id, result.primary), result)
                completed += result.state == "complete"
                failed += result.state == "failed"
                print(
                    canonical(
                        {
                            "event": result.state,
                            "origin": result.primary.identity.origin,
                            "name": result.primary.identity.name,
                            "observations": len(result.observations),
                            "seconds": round(result.elapsed_seconds, 3),
                            "error": result.error,
                            "completed": completed,
                            "cached": cached,
                            "failed": failed,
                        }
                    ),
                    flush=True,
                )
        summary = {
            "plan_id": plan_id,
            "protocol_id": protocol_id,
            "planned": len(references),
            "completed": completed + cached,
            "cached": cached,
            "failed": failed,
            "pending": len(references) - completed - cached - failed,
            "elapsed_seconds": time.monotonic() - started,
            "output_database": portable_path(output_db, base=output_db.parent),
        }
        store.put(PLAN_NAMESPACE, plan_id + ":status", summary)
    print(canonical(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database",
        type=Path,
        action="append",
        help="Existing primary statistics, opened read-only; repeat for multiple files",
    )
    parser.add_argument("--analysis-id", required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-db", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--concurrency", type=parse_concurrency, default=2)
    parser.add_argument("--limit", type=int, help="Bound newly measured tasks; the full selection remains planned")
    args = parser.parse_args()
    result = analyze(
        args.database,
        args.analysis_id,
        args.selection,
        args.output_db,
        args.probe,
        concurrency=args.concurrency,
        limit=args.limit,
    )
    if result["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
