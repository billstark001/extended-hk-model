"""Authenticated observations for the recommendation-variant paper figures.

The published metric collection retains the adaptive grid but only exports its
16-step observations.  Reuse overlapping observations and evaluate only missing
adaptive points, keeping the paper's activity clock and formation AUC exactly.
All derived observations and resumable per-path receipts remain outside Git.
"""

from __future__ import annotations

import inspect
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from common.experiments.lifecycle import session_lock
from common.io.json import fingerprint, sha
from common.io.references import portable_path, resolve_path
from common.storage.documents import DocumentStore, DocumentWriter, encode_document
from common.storage.tables import _table_chunks
from ehk.analysis.storage import read_table
from ehk.analysis.trajectories import piecewise_linear_integral_trapz
from ehk.domain import parse_dataclass
from ehk.metrics.evaluation import MeasurementEvaluator
from ehk.metrics.state import MeasurementRecord
from ehk.micro.observables import calc_active_step, get_triads_stats
from experiments.paper.sensitivity.recommender_variants import design
from experiments.paper.validation.pathway_metrics.alignment import core, raw
from experiments.paper.validation.pathway_metrics.alignment.contracts import (
    CollectionConfiguration,
    CollectionManifest,
    CollectionReceipt,
    ComparisonManifest,
    PathProvenance,
    PreparedPath,
    ReportManifest,
)
from experiments.paper.validation.pathway_metrics.alignment.portability import compatible_sources

CONDITIONS = ((0.35, 0, "epsilon"), (0.45, 0, "core"), (0.55, 0, "epsilon"), (0.45, 2, "history"), (0.45, 6, "history"))
_LOCAL = threading.local()
PUBLICATION_PATHS = "recommender-publication.paths"
PUBLICATION_CONFIGURATIONS = "recommender-publication.configurations"
PUBLICATION_GENERATIONS = "recommender-publication.generations"
PUBLICATION_IMPORTS = "recommender-publication.imports"


@dataclass(frozen=True, slots=True)
class PublicationValues:
    formation_auc: float | None
    active_step: int
    closed_triads: int
    adaptive_points: int
    supplemental_points: int


@dataclass(frozen=True, slots=True)
class PublicationConfiguration:
    schema: int
    helpers: dict[str, str]
    measurement: CollectionConfiguration


@dataclass(frozen=True, slots=True)
class PublicationReceipt:
    schema: int
    identity: PathProvenance
    canonical_receipt_sha256: str
    implementation: str
    values: PublicationValues
    payload_sha256: str


@dataclass(frozen=True, slots=True)
class PublicationJob:
    path: PreparedPath
    receipt: CollectionReceipt
    receipt_sha256: str
    implementation: str
    cached: PublicationReceipt | None = None
    raw_base: str = "."


@dataclass(frozen=True, slots=True)
class PublicationGeneration:
    schema: int
    status: str
    implementation: str
    source_fingerprint: str
    paths: dict[str, str]
    source: dict[str, Any]


@dataclass(frozen=True, slots=True)
class PublicationImport:
    schema: int
    manifest_path: str
    manifest_sha256: str
    legacy_reader_sha256: str
    source_fingerprint: str
    imported_paths: int
    upgraded_keys_sha256: str
    path_base: str | None = None

    @property
    def identity(self):
        """Authenticate the imported artifact; its mount is audit provenance."""
        return {name: value for name, value in asdict(self).items() if name not in ("manifest_path", "path_base")}


@dataclass(frozen=True, slots=True)
class PublicationInputs:
    frame: pd.DataFrame
    source: dict[str, Any]
    jobs: tuple[PublicationJob, ...]
    configuration: PublicationConfiguration
    generation: str


def _require(value, message):
    if not value:
        raise ValueError(message)


def _central(frame):
    return frame.loc[
        np.isclose(frame.influence, 0.05)
        & np.isclose(frame.rewiring, 0.05)
        & np.isclose(frame.repost, 0.1)
        & frame.arm.isin(design.main_arms())
    ].copy()


def _validate_cohort(frame, plan):
    """Require all five planned conditions and the same 16 initialization seeds."""
    _require(not frame.duplicated(core.PATH_KEYS).any(), "duplicate publication path identity")
    _require(len(frame) == 1120, "publication cohort requires 5 x 16 x 14 main-arm paths")
    _require(
        set(frame.profile) == {design.STUDY} and set(frame.stage) == {"full"},
        "publication cohort has an unexpected profile or stage",
    )
    _require(set(frame.plan_fingerprint) == {plan.plan_fingerprint}, "publication paths use another plan")
    planned = {task.id: task for task in plan.tasks}
    frame["seed"] = frame.seed1.astype(str) + ":" + frame.seed2.astype(str)
    condition_seeds = []
    covered = set()
    for epsilon, history, sensitivity in CONDITIONS:
        selected = frame[np.isclose(frame.epsilon, epsilon) & frame.history.eq(history)]
        _require(
            len(selected) == 224 and set(selected.sensitivity) == {sensitivity},
            f"incomplete/unplanned publication condition epsilon={epsilon}, history={history}",
        )
        _require(selected.task_id.nunique() == 16, "each publication condition requires 16 tasks")
        _require(set(selected.arm) == set(design.main_arms()), "publication condition differs from main arms")
        _require(selected.groupby("task_id").arm.nunique().eq(14).all(), "task misses a main arm")
        _require(selected.groupby("task_id").seed.nunique().eq(1).all(), "arms do not share initialization seeds")
        _require(selected.seed.nunique() == 16, "publication condition repeats an initialization seed")
        for task_id, block in selected.groupby("task_id"):
            _require(task_id in planned, "publication task is absent from the frozen plan")
            task = planned[task_id]
            hk, rng = task.metadata.HKParams, task.metadata.RNG
            _require(
                (
                    hk.Influence,
                    hk.RewiringRate,
                    hk.RepostRate,
                    hk.Tolerance,
                    task.metadata.PostRetainCount,
                    task.sensitivity,
                )
                == (0.05, 0.05, 0.1, epsilon, history, sensitivity),
                "publication coordinates differ from the frozen task",
            )
            _require(
                set(block.seed1.astype(str)) == {str(rng.Seed1)} and set(block.seed2.astype(str)) == {str(rng.Seed2)},
                "publication seeds differ from the frozen task",
            )
        condition_seeds.append(set(selected.seed))
        covered.update(selected.index)
    _require(
        len(covered) == len(frame) and all(seeds == condition_seeds[0] for seeds in condition_seeds),
        "five publication conditions must share the same 16 initialization seeds",
    )
    for column in ("I_w", "end_separation", "opinion_peaks", "end_step"):
        _require(np.isfinite(frame[column].to_numpy(float)).all(), f"nonfinite publication {column}")
    _require(
        frame.opinion_peaks.ge(1).all() and frame.opinion_peaks.mod(1).eq(0).all(),
        "terminal KDE peak counts must be positive integers",
    )
    _require(
        frame.start_step.eq(0).all()
        and frame.prefix_start.eq(0).all()
        and frame.end_step.eq(frame.trajectory_end).all(),
        "publication paths omit their full prefix",
    )
    core.validate_endpoint_column(frame, True)
    return frame


def _checked_file(directory, name, expected):
    path = directory / name
    _require(
        name in expected and path.is_file() and sha(path) == expected[name],
        f"raw source changed after canonical metric collection: {path}",
    )
    return path


def _cache_key(identity, receipt_digest, implementation):
    return fingerprint(dict(path=identity, canonical_receipt_sha256=receipt_digest, implementation=implementation))


def _validate_values(values: PublicationValues, job: PublicationJob):
    for name in ("active_step", "closed_triads", "adaptive_points", "supplemental_points"):
        value = getattr(values, name)
        _require(type(value) is int and value >= 0, f"publication {name} must be a nonnegative integer")
    steps = job.receipt.result.evaluation.adaptive_steps
    expected_missing = len(set(steps) - {point.step for point in job.receipt.result.points})
    _require(
        values.adaptive_points == len(steps) and values.supplemental_points == expected_missing,
        "publication payload sampling differs from the canonical receipt",
    )
    _require(values.active_step <= job.path.end_step, "publication activity time exceeds the true endpoint")
    _require(
        (values.active_step > 0 and values.formation_auc is not None and np.isfinite(values.formation_auc))
        or (values.active_step == 0 and values.formation_auc is None),
        "publication formation AUC and activity time disagree or are nonfinite",
    )


def _receipt(job: PublicationJob, values: PublicationValues) -> PublicationReceipt:
    _validate_values(values, job)
    return PublicationReceipt(1, job.path.identity, job.receipt_sha256, job.implementation, values, fingerprint(values))


def _read_receipt(store, job: PublicationJob) -> PublicationReceipt | None:
    key = _cache_key(job.path.identity, job.receipt_sha256, job.implementation)
    document = store.get(PUBLICATION_PATHS, key)
    if document is None:
        return None
    saved = parse_dataclass(PublicationReceipt, document)
    _require(
        saved.schema == 1
        and saved.identity == job.path.identity
        and saved.canonical_receipt_sha256 == job.receipt_sha256
        and saved.implementation == job.implementation,
        "publication SQLite receipt source or numerical identity differs",
    )
    _require(saved.payload_sha256 == fingerprint(saved.values), "publication SQLite receipt payload changed")
    _validate_values(saved.values, job)
    return saved


def _derived_path(job: PublicationJob):
    path, saved = job.path, job.receipt
    directory = resolve_path(path.raw_directory, base=Path(job.raw_base))
    _require(directory.is_dir(), f"raw trajectory is unavailable: {directory}")
    # These files suffice for an exact endpoint snapshot and bind the lazily
    # checksummed trajectory chunks used by supplemental adaptive measurements.
    for name in ("metadata.json", "trajectory.json"):
        _checked_file(directory, name, saved.raw_sha256)
    metadata = raw._validate_raw(directory, path, ())
    snapshots = [(step, file) for step, file in raw._graph_snapshots(directory) if step == path.end_step]
    _require(len(snapshots) <= 1, "multiple graph snapshots at the true endpoint")
    if snapshots:
        _checked_file(directory, snapshots[0][1].name, saved.raw_sha256)
    if job.cached is not None:
        # Cached values are decoded and authenticated at the SQLite boundary.
        return job.cached.values, True
    points = {point.step: point.I_s for point in saved.result.points}
    steps = np.asarray(saved.result.evaluation.adaptive_steps, dtype=np.int64)
    _require(
        len(steps) >= 2 and steps[0] == 0 and steps[-1] == path.end_step and np.all(np.diff(steps) > 0),
        "canonical adaptive grid omits the true path endpoints",
    )
    missing = [int(step) for step in steps if int(step) not in points]
    if missing or not snapshots:
        # Native graph replay may use any stored snapshot and the event stream.
        # Authenticate these before reading, as the canonical collector does.
        _require(
            raw._raw_sources(directory) == saved.raw_sha256, "raw histories differ from the frozen canonical receipt"
        )
        from smp_bindings import RawSimulationRecord

        with RawSimulationRecord(str(directory.parent), metadata) as record:
            _require(record.max_step == path.end_step, "raw endpoint differs from the canonical path")
            if missing:
                measured = MeasurementRecord.from_saved_record(record)
                if not hasattr(_LOCAL, "evaluator"):
                    _LOCAL.evaluator = MeasurementEvaluator()
                for step in missing:
                    points[step] = _LOCAL.evaluator.subjective(measured, step)
            graph = record.get_graph(path.end_step).copy() if not snapshots else None
    else:
        graph = None
    if snapshots:
        from smp_bindings.model_state import load_gonum_graph_dump

        graph = load_gonum_graph_dump(str(snapshots[0][1]), check_sanity=False)
    _require(graph is not None and graph.is_directed(), "terminal graph must be directed")
    _require(
        all(isinstance(node, int) and 0 <= node < metadata.NodeCount for node in graph),
        "terminal graph nodes differ from the recorded population",
    )
    graph.add_nodes_from(range(metadata.NodeCount))
    adjacency = nx.to_numpy_array(
        graph, nodelist=range(metadata.NodeCount), dtype=float, weight=None, multigraph_weight=min
    )
    triads = int(get_triads_stats(adjacency)[0])
    subjective = np.asarray([points[int(step)] for step in steps], dtype=float)
    _require(np.isfinite(subjective).all(), "nonfinite adaptive subjective index")
    active = int(calc_active_step(steps, subjective, 0.98, 0.75)[1])
    auc = float(piecewise_linear_integral_trapz(steps / active, subjective, 0, 1)) if active > 0 else None
    payload = PublicationValues(auc, active, triads, len(steps), len(missing))
    _validate_values(payload, job)
    return payload, False


def _authenticate_receipt_points(store, jobs, collected):
    """Stream 4096-row authenticated chunks, comparing selected scalar points."""
    name = "indices.csv.gz"
    index = store.get("tables", name)
    _require(index is not None, "canonical scalar index table is missing")
    digest = fingerprint(encode_document(index))
    _require(
        collected.sqlite_tables.get(name) == digest,
        "canonical scalar table index differs from the committed collection",
    )
    columns = index["columns"]
    positions = {name: columns.index(name) for name in raw.POINT_COLUMNS}
    expected = {}
    for job in jobs:
        path = job.path
        key = tuple(getattr(path, name) for name in core.PATH_KEYS)
        points = {}
        for point in job.receipt.result.points:
            _require(
                all(getattr(point, name) == getattr(path, name) for name in (*core.PATH_KEYS, *core.PROVENANCE)),
                "canonical receipt point provenance differs from its path",
            )
            _require(point.step not in points, "duplicate fixed point in canonical path receipt")
            points[point.step] = point
        expected[key] = points
    count = sum(len(points) for points in expected.values())
    if "format" in index:
        batches = _table_chunks(store, name, index)
    else:
        batches = ([list(row[column] for column in columns) for row in index["rows"]],)
    checked = 0
    print("Publication data: cross-checking canonical scalar receipts in bounded chunks", file=sys.stderr, flush=True)
    for batch in batches:
        for row in batch:
            key = tuple(row[positions[name]] for name in core.PATH_KEYS)
            if key not in expected:
                continue
            step = row[positions["step"]]
            point = expected[key].pop(step, None)
            _require(point is not None, "canonical scalar table has a duplicate or unrecorded selected point")
            _require(
                all(row[positions[name]] == getattr(point, name) for name in raw.POINT_COLUMNS),
                "canonical receipt fixed-point values differ from the authenticated scalar table",
            )
            checked += 1
    _require(
        checked == count and not any(expected.values()), "authenticated scalar table omits selected receipt points"
    )
    print(f"Publication data: authenticated {checked} selected scalar points", file=sys.stderr, flush=True)
    return digest, checked


def _publication_inputs(preparation: Path, metrics: Path) -> PublicationInputs:
    """Authenticate the frozen generation and build typed main-arm jobs."""
    preparation, metrics = (resolve_path(value, base=Path.cwd()) for value in (preparation, metrics))
    print("Publication data: authenticating canonical inputs", file=sys.stderr, flush=True)
    prepared = core.authenticate_preparation(preparation)
    compared = core.load_contract(metrics / "alignment/comparison.json", ComparisonManifest)
    reported = core.load_contract(metrics / "report/report.json", ReportManifest)
    collected = core.load_contract(metrics / "collection/collection.json", CollectionManifest)
    _require(
        compared.status == reported.status == collected.status == "complete",
        "publication figures require complete canonical metrics and terminal-peak reports",
    )
    _require(
        compared.preparation_sha256 == reported.preparation_sha256 == sha(preparation / "preparation.json"),
        "canonical comparison/report belong to another preparation",
    )
    _require(
        reported.comparison_sha256 == sha(metrics / "alignment/comparison.json")
        and compared.collection_sha256 == sha(metrics / "collection/collection.json"),
        "canonical metric generation identity differs",
    )
    _require(
        core.endpoint_mode(compared) and core.endpoint_mode(reported) and core.endpoint_mode(collected),
        "publication I_w requires the paper's endpoint complement",
    )
    _require(
        compared.coverage["paths"].pending == compared.coverage["points"].pending == 0
        and reported.paths == prepared.paths == collected.completed_paths,
        "canonical metric cohort is incomplete",
    )
    for subdirectory, manifest in (("alignment", compared), ("report", reported)):
        core._authenticate_files(metrics / subdirectory, manifest)
    _require(
        len(prepared.sources) == 1 and prepared.sources[0].profile == design.STUDY,
        "publication preparation must contain exactly the recommendation-variant study",
    )
    source = prepared.sources[0]
    layout = core._bundle_layout(resolve_path(source.bundle, base=preparation))
    _require(
        sha(layout.manifest_path) == source.manifest_sha256 and layout.plan.plan_fingerprint == source.plan_fingerprint,
        "prepared frozen bundle identity differs",
    )
    design.validate_plan(layout.plan)
    configuration = core.load_contract(metrics / "collection/configuration.json", CollectionConfiguration)
    _require(
        sha(metrics / "collection/configuration.json") == collected.files["configuration.json"],
        "supplemental adaptive measurements require the canonical collector's numerical implementation",
    )
    source_compatibility = compatible_sources(configuration.metrics, raw._source_configuration())
    frame = _validate_cohort(_central(read_table(metrics / "report", "endpoint_states.csv.gz")), layout.plan)
    prepared_paths = _central(read_table(preparation, "paths.csv"))
    _require(
        set(map(tuple, frame[core.PATH_KEYS].to_numpy())) == set(map(tuple, prepared_paths[core.PATH_KEYS].to_numpy())),
        "publication report differs from the prepared path cohort",
    )
    # Check actual endpoint, seed and raw identities against the frozen preparation.
    check = frame.merge(prepared_paths, on=core.PATH_KEYS, suffixes=("", "_prepared"), validate="one_to_one")
    for name in (*core.PROVENANCE, "start_step", "end_step", "epsilon", "history", "seed1", "seed2"):
        _require(
            check[name].astype(str).eq(check[name + "_prepared"].astype(str)).all(),
            f"publication {name} differs from the frozen preparation",
        )
    reader_hashes = {
        "publication_data": sha(Path(__file__)),
        "observable_helpers": sha(Path(inspect.getfile(calc_active_step))),
        "trajectory_integral": sha(Path(inspect.getfile(piecewise_linear_integral_trapz))),
        "metric_evaluator": sha(Path(inspect.getfile(MeasurementEvaluator))),
    }
    numerical = PublicationConfiguration(
        1, {name: digest for name, digest in reader_hashes.items() if name != "publication_data"}, configuration
    )
    implementation = fingerprint(numerical)
    jobs, receipt_hashes = [], {}
    with DocumentStore(metrics / "collection/analysis.sqlite", readonly=True) as store:
        for row in frame.itertuples(index=False):
            path = PreparedPath(*(getattr(row, field.name) for field in fields(PreparedPath)))
            document = store.get("metric_comparison.paths", fingerprint(path.identity))
            _require(document is not None, "canonical path receipt is missing")
            saved = parse_dataclass(CollectionReceipt, document)
            _require(
                saved.identity == path.identity and saved.configuration_fingerprint == fingerprint(configuration),
                "canonical path receipt identity differs",
            )
            _require(
                saved.result.path.I_w == row.I_w and saved.result.path.trajectory_end == path.end_step,
                "canonical path receipt disagrees with the authenticated endpoint report",
            )
            digest = fingerprint(document)
            receipt_hashes[f"{row.task_id}/{row.arm}"] = digest
            jobs.append(PublicationJob(path, saved, digest, implementation, raw_base=str(preparation)))
        indices_fingerprint, checked_points = _authenticate_receipt_points(store, jobs, collected)
    metadata = dict(
        schema=1,
        plan_fingerprint=layout.plan.plan_fingerprint,
        preparation=portable_path(preparation, base=metrics),
        metrics=".",
        path_base="metrics",
        preparation_sha256=sha(preparation / "preparation.json"),
        comparison_sha256=sha(metrics / "alignment/comparison.json"),
        collection_sha256=sha(metrics / "collection/collection.json"),
        report_sha256=sha(metrics / "report/report.json"),
        bundle_manifest_sha256=source.manifest_sha256,
        canonical_path_receipts=receipt_hashes,
        reader_sha256=reader_hashes,
        canonical_indices_fingerprint=indices_fingerprint,
        crosschecked_points=checked_points,
        numerical_implementation=implementation,
        numerical_implementation_fingerprint=implementation,
        source_compatibility_sha256=source_compatibility,
        conditions=[dict(epsilon=e, history=h, sensitivity=s) for e, h, s in CONDITIONS],
        initialization_seeds=sorted(frame.seed.unique()),
        unique_paths=len(frame),
        definitions=dict(
            I_w="Canonical chronological signed integral, full 0..actual T prefix, including (1-I_p(T))*I_h(T); no clipping.",
            end_separation="Independent P(T) at each arm's true recorded endpoint; not I_p(T).",
            formation_auc="Integral of canonical adaptive I_s over t/t_a in [0,1], using piecewise-linear interpolation; t_a=calc_active_step(adaptive_steps,I_s,.98,.75)[1]. Nonpositive t_a gives missing AUC.",
            adaptive_sampling="Original accepted adaptive grid from each canonical path receipt; overlap reused from measured prepared points; only missing I_s values recomputed with identical MeasurementEvaluator configuration.",
            closed_triads="Directed transitive two-path closures sum((A@A)*A), with multiplicity, on the actual terminal graph; same get_triads_stats as the paper.",
            opinion_peaks="Canonical report KDE mode count at the true recorded endpoint; categories 1, 2, >=3, independent of absorption classification.",
        ),
    )
    generation = fingerprint(
        dict(
            implementation=implementation,
            preparation=metadata["preparation_sha256"],
            comparison=metadata["comparison_sha256"],
            collection=metadata["collection_sha256"],
            report=metadata["report_sha256"],
            paths=receipt_hashes,
        )
    )
    metadata["cache_generation_fingerprint"] = generation
    return PublicationInputs(frame, metadata, tuple(jobs), numerical, generation)


def _cache_location(preparation, metrics, cache):
    cache = Path(cache).resolve()
    for source in (resolve_path(preparation, base=Path.cwd()), resolve_path(metrics, base=Path.cwd())):
        _require(
            cache != source and source not in cache.parents and cache not in source.parents,
            "derived publication data must be separate from canonical inputs",
        )
    return cache


def _write_configuration(writer, inputs):
    key = fingerprint(inputs.configuration)
    document = writer.get(PUBLICATION_CONFIGURATIONS, key)
    if document is not None:
        _require(
            parse_dataclass(PublicationConfiguration, document) == inputs.configuration,
            "publication numerical configuration changed",
        )
    else:
        writer.put(PUBLICATION_CONFIGURATIONS, key, inputs.configuration)


def _complete_source(inputs, values, cache):
    return dict(
        inputs.source,
        cache_database="analysis.sqlite",
        cache_path_base="cache",
        cache_generation=inputs.generation,
        adaptive_points=sum(value.adaptive_points for value in values),
        supplemental_points=sum(value.supplemental_points for value in values),
        nonpositive_activity_paths=sum(value.active_step <= 0 for value in values),
    )


def _write_generation(writer, inputs, values, cache):
    paths = {
        _cache_key(job.path.identity, job.receipt_sha256, job.implementation): fingerprint(value)
        for job, value in zip(inputs.jobs, values, strict=True)
    }
    source = _complete_source(inputs, values, cache)
    writer.put(
        PUBLICATION_GENERATIONS,
        inputs.generation,
        PublicationGeneration(1, "complete", fingerprint(inputs.configuration), inputs.generation, paths, source),
    )
    return source


def load_publication_data(preparation: Path, metrics: Path, cache: Path) -> tuple[pd.DataFrame, dict]:
    """Read typed SQLite receipts or commit newly measured paths with one writer.

    JSON path files are never read here.  Legacy JSON data require the explicit
    authenticated ``import_json_cache`` operation before normal rendering.
    """
    cache = _cache_location(preparation, metrics, cache)
    inputs = _publication_inputs(preparation, metrics)
    print(
        f"Publication data: evaluating {len(inputs.jobs)} paths (four workers; SQLite receipts)",
        file=sys.stderr,
        flush=True,
    )
    values, cache_hits, started = [], 0, time.monotonic()
    with session_lock(cache / "runtime"), DocumentWriter(cache / "analysis.sqlite") as writer:
        _write_configuration(writer, inputs)
        jobs = tuple(replace(job, cached=_read_receipt(writer, job)) for job in inputs.jobs)
        # Workers never own a SQLite connection. The parent commits each complete
        # path in its own acknowledged transaction, retaining resumable progress.
        with ThreadPoolExecutor(max_workers=4) as executor:
            for index, ((result, cached), job) in enumerate(zip(executor.map(_derived_path, jobs), jobs), 1):
                if not cached:
                    key = _cache_key(job.path.identity, job.receipt_sha256, job.implementation)
                    writer.put(PUBLICATION_PATHS, key, _receipt(job, result))
                values.append(result)
                cache_hits += int(cached)
                if index % 80 == 0 or index == len(jobs):
                    print(
                        f"Publication data: {index}/{len(jobs)} paths; {cache_hits} cached; "
                        f"{time.monotonic() - started:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
        source = _write_generation(writer, inputs, values, cache)
        writer.seal()
    frame = pd.concat([inputs.frame.reset_index(drop=True), pd.DataFrame([asdict(value) for value in values])], axis=1)
    return frame, source


def import_json_cache(preparation: Path, metrics: Path, cache: Path, legacy_manifest: Path) -> dict:
    """Explicitly upgrade this study's authenticated first-render JSON receipts.

    The old complete render manifest, its original output hashes, canonical
    receipt identities, numerical helpers and payload hashes must all agree.
    The operation reads only the exact declared old cache keys; normal loading
    has no JSON fallback.  Import provenance is committed in the new SQLite DB.
    """
    cache = _cache_location(preparation, metrics, cache)
    legacy_manifest = resolve_path(legacy_manifest, base=Path.cwd())
    legacy = json.loads(legacy_manifest.read_text(encoding="utf-8"))
    _require(
        legacy.get("schema") == 1 and legacy.get("state") == "complete",
        "legacy cache import requires a complete first-render manifest",
    )
    inputs = _publication_inputs(preparation, metrics)
    source = legacy["source"]
    _require(
        legacy.get("observations") == len(inputs.jobs) == source.get("unique_paths"),
        "legacy manifest has a different publication cohort",
    )
    for name in (
        "plan_fingerprint",
        "preparation_sha256",
        "comparison_sha256",
        "collection_sha256",
        "report_sha256",
        "bundle_manifest_sha256",
        "canonical_path_receipts",
        "initialization_seeds",
    ):
        _require(source.get(name) == inputs.source[name], f"legacy source generation differs: {name}")
    old_helpers = source["reader_sha256"]
    _require(
        legacy.get("data_reader_sha256") == old_helpers.get("publication_data")
        and isinstance(old_helpers.get("publication_data"), str)
        and len(old_helpers["publication_data"]) == 64,
        "legacy reader hash is missing or inconsistent",
    )
    _require(
        {name: digest for name, digest in old_helpers.items() if name != "publication_data"}
        == inputs.configuration.helpers,
        "legacy numerical helper implementation differs",
    )
    files = legacy.get("files", {})
    _require("observations.csv" in files, "legacy manifest must authenticate its observation export")
    for relative, expected in files.items():
        path = (legacy_manifest.parent / relative).resolve()
        _require(
            path.is_relative_to(legacy_manifest.parent) and path.is_file() and sha(path) == expected,
            f"legacy rendered output changed: {relative}",
        )
    observed = pd.read_csv(legacy_manifest.parent / "observations.csv", float_precision="round_trip")
    _require(
        len(observed) == len(inputs.jobs) and not observed.duplicated(["task_id", "arm"]).any(),
        "legacy observation export has an ambiguous cohort",
    )
    observed = observed.set_index(["task_id", "arm"])
    old_implementation = fingerprint(
        dict(schema=1, helpers=old_helpers, configuration=inputs.configuration.measurement)
    )
    payloads, upgraded = [], {}
    for job in inputs.jobs:
        old_key = _cache_key(job.path.identity, job.receipt_sha256, old_implementation)
        path = legacy_manifest.parent / "data/paths" / f"{old_key}.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        _require(
            document.get("identity") == old_key and document.get("payload_sha256") == fingerprint(document["values"]),
            "legacy path identity or payload hash differs",
        )
        values = parse_dataclass(PublicationValues, document["values"])
        _validate_values(values, job)
        identity = (job.path.task_id, job.path.arm)
        _require(identity in observed.index, "legacy observation export omits a selected path")
        row = observed.loc[identity]
        for field in fields(PublicationValues):
            value, exported = getattr(values, field.name), row[field.name]
            _require(
                (value is None and pd.isna(exported)) or value == exported,
                f"legacy cache payload differs from authenticated export: {field.name}",
            )
        payloads.append(values)
        upgraded[old_key] = _cache_key(job.path.identity, job.receipt_sha256, job.implementation)
    provenance = PublicationImport(
        2,
        portable_path(legacy_manifest, base=cache),
        sha(legacy_manifest),
        old_helpers["publication_data"],
        inputs.generation,
        len(payloads),
        fingerprint(upgraded),
        path_base="cache",
    )
    with session_lock(cache / "runtime"), DocumentWriter(cache / "analysis.sqlite") as writer:
        _write_configuration(writer, inputs)
        for job, values in zip(inputs.jobs, payloads, strict=True):
            existing = _read_receipt(writer, job)
            _require(
                existing is None or existing.values == values, "import would replace different SQLite measurements"
            )
            writer.put(
                PUBLICATION_PATHS,
                _cache_key(job.path.identity, job.receipt_sha256, job.implementation),
                _receipt(job, values),
            )
        writer.put(PUBLICATION_IMPORTS, fingerprint(provenance.identity), provenance)
        _write_generation(writer, inputs, payloads, cache)
        writer.seal()
    print(
        f"Publication data: explicitly imported {len(payloads)} verified JSON receipts into SQLite",
        file=sys.stderr,
        flush=True,
    )
    return asdict(provenance)
