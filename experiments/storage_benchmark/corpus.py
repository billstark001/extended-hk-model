"""Read-only research sources and deterministic, explicitly synthetic extensions.

No benchmark timer or database adapter belongs in this module. Numerical arrays
remain NumPy values until a shared benchmark codec prepares them for a backend.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.paper.protocols import execution_tasks
from ehk.analysis.storage import StudyStore
from ehk.domain import StagedResult, parse_plan, read_plan, to_wire

ROOT = Path(__file__).resolve().parents[2]
CORPUS_SEED = 2026112201
CORPUS_REVISION = "research-storage-corpus-v3"
FULL_PAPER_COUNT = 14099
PROFILES = ("actual_available", "full_paper", "versioned_2x")
PAPER_PROFILES = ("confidence_boundary", "main_scan", "pathway_cases", "closure_comparison")


@dataclass(frozen=True)
class SourcePaths:
    schema_database: Path
    study: Path
    probe_directory: Path


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _json_bytes(value):
    return len(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def _source(path, **values):
    return {"path": str(Path(path).resolve()), "sha256": _sha(path), **values}


def _snapshot(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"storage corpus source is unavailable: {path}")
    wal = Path(str(path) + "-wal")
    if wal.is_file() and wal.stat().st_size:
        raise ValueError(f"use a frozen SQLite backup with no pending WAL: {path}")
    return _source(path)


def paper_tasks():
    """Serialize typed designs at the corpus boundary, retaining current profile names."""
    tasks = [dict(to_wire(task), mode=profile)
             for profile in PAPER_PROFILES for task in execution_tasks(profile)]
    if len(tasks) != FULL_PAPER_COUNT:
        raise ValueError("original paper task count changed; revise this corpus explicitly")
    return tasks


def load_sources(paths: SourcePaths | None = None):
    """Measure available exports; fail rather than silently invent missing sources.

    All SQLite access is read-only. Only schema/provenance and source identities
    are retained, not the full corpus or all observed trajectories.
    """
    if paths is None:
        raise ValueError("explicit --schema-database, --study and --probe-directory are required")
    schema_database = Path(paths.schema_database).resolve()
    study = Path(paths.study).resolve()
    probe_directory = Path(paths.probe_directory).resolve()
    required = [schema_database, study / "plan.json", study / "analysis.sqlite",
                probe_directory / "counterfactual_probe_baseline.npz"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"storage corpus source is unavailable: {path}")
    schema_source = _snapshot(schema_database)
    actual_source = _snapshot(study / "analysis.sqlite")
    plan_source = _source(study / "plan.json")
    with closing(sqlite3.connect(schema_database.as_uri() + "?mode=ro", uri=True)) as database:
        rows = database.execute("SELECT body FROM documents ORDER BY namespace,key").fetchall()
    rows = [(row, json.loads(row[0])) for row in rows]
    rows = [(row, item) for row, item in rows
            if all(item.get(key) is not None for key in ("name", "metadata", "protocol", "source"))]
    if not rows:
        raise ValueError("the analysis schema database contains no statistics documents")
    schemas = [item for _, item in rows]
    schema = next((value for value in schemas if value.get("name", "").endswith("_full")), schemas[0])
    plan = read_plan(study / "plan.json")
    if plan.profile != "staged":
        raise ValueError("storage calibration requires an explicitly selected staged study")
    tasks = {task.id: to_wire(task) for task in plan.tasks}
    references, branches, final_sizes = Counter(), Counter(), Counter()
    actual_ids, real_records = [], []
    with StudyStore(study, readonly=True) as store:
        for task in plan.tasks:
            entry = store.get_task(task, plan)
            if entry is None:
                continue
            result = entry.result
            if not isinstance(result, StagedResult):
                raise ValueError(f"not a staged observation: {task.id}")
            references[len(result.reference.endpoints)] += 1
            final_sizes[len(result.reference.final_opinions)] += 1
            for stage in result.stages.values():
                for arm in stage.arms.values():
                    branches[len(arm.endpoints)] += 1
                    final_sizes[len(arm.final_opinions)] += 1
            actual_ids.append(task.id)
            real_records.append(dict(task_id=task.id, document_sha256=_identity(to_wire(entry))))
    if not actual_ids:
        raise ValueError("no committed staged observations are available")
    probe_files = sorted(probe_directory.glob("counterfactual_probe_*.npz"))
    probe_shapes = {}
    for path in probe_files:
        with np.load(path, allow_pickle=False) as arrays:
            shapes = {
                name: list(arrays[name].shape)
                for name in arrays.files
                if arrays[name].ndim and arrays[name].dtype.kind in "fiub"
            }
        if probe_shapes and shapes != probe_shapes:
            raise ValueError("observed mechanism probe array shapes differ")
        probe_shapes = shapes
    if not probe_shapes:
        raise ValueError("mechanism probes contain no numeric arrays")
    generated_tasks = paper_tasks()
    combined = references + branches
    lengths = np.array(sorted(combined), dtype=np.int64)
    counts = np.array([combined[int(length)] for length in lengths], dtype=np.float64)
    schema_measurements = [
        {
            "name": item["name"],
            "field_count": len(item),
            "encoded_document_bytes": len(row[0].encode()),
            "metadata_bytes": _json_bytes(item["metadata"]),
            "protocol_bytes": _json_bytes(item["protocol"]),
            "source_bytes": _json_bytes(item["source"]),
            "row_sha256": hashlib.sha256(row[0].encode()).hexdigest(),
        }
        for row, item in rows
    ]
    for source in (schema_source, actual_source):
        if _snapshot(source["path"]) != source:
            raise ValueError(f"corpus source changed during inventory: {source['path']}")
    if _sha(plan_source["path"]) != plan_source["sha256"]:
        raise ValueError("corpus source plan changed during inventory")
    return {
        "schema": schema,
        "tasks": generated_tasks,
        "actual_tasks": tasks,
        "actual_ids": actual_ids,
        "actual_study": str(study),
        "actual_plan": to_wire(plan),
        "actual_protocol": to_wire(plan.protocol),
        "lengths": lengths,
        "length_probabilities": counts / counts.sum(),
        "final_opinion_size": final_sizes.most_common(1)[0][0],
        "probe_shapes": probe_shapes,
        "provenance": {
            "schema_database": schema_source,
            "schema_rows": schema_measurements,
            "actual_plan": plan_source,
            "actual_database": actual_source,
            "actual_records": real_records,
            "mechanism_probes": [_source(path) for path in probe_files],
            "original_scenario_source": _source(ROOT / "experiments/paper/protocols.py"),
            "original_mode_counts": dict(Counter(task["mode"] for task in generated_tasks)),
            "observed_reference_lengths": dict(references),
            "observed_branch_lengths": dict(branches),
            "observed_final_opinion_sizes": dict(final_sizes),
            "observed_probe_shapes": probe_shapes,
            "unavailable": ["full original-paper wide statistics and bulk raw runs on the unmounted external volume"],
        },
    }


def get_profile(profile="full_paper", *, sources=None):
    """Return count and auditable measured-source/assumption information."""
    if profile not in PROFILES:
        raise ValueError(f"unknown corpus profile: {profile}")
    sources = load_sources() if sources is None else sources
    actual = profile == "actual_available"
    revisions = 2 if profile == "versioned_2x" else 1
    return {
        "profile": profile,
        "count": len(sources["actual_ids"]) if actual else FULL_PAPER_COUNT * revisions,
        "revisions": revisions,
        "corpus_revision": CORPUS_REVISION,
        "seed": CORPUS_SEED,
        "data_kind": "transformed_actual_summaries" if actual else "research-scale_calibrated_synthetic",
        "source_type": "actual_saved_staged_summaries" if actual else "synthetic_extension_of_real_task_coordinates",
        "array_length_distribution": {
            "measured_reference": deepcopy(sources["provenance"]["observed_reference_lengths"]),
            "measured_branches": deepcopy(sources["provenance"]["observed_branch_lengths"]),
            "synthetic_point_lengths": sources["lengths"].tolist() if not actual else None,
            "synthetic_point_probabilities": sources["length_probabilities"].tolist() if not actual else None,
            "final_opinions": sources["final_opinion_size"],
            "mechanism_grids": deepcopy(sources["probe_shapes"]),
        },
        "provenance": deepcopy(sources["provenance"]),
        "assumptions": []
        if actual
        else [
            "The complete original-paper task coordinates are real, but generated numerical results are not simulations.",
            "Observation-length probabilities are measured across the selected staged branches/reference runs, not the offline original scan.",
            "The measured staged length mixture is transferred to the original-paper analysis schema as a storage-size assumption.",
            "Final-opinion count is calibrated from the selected summaries, not an observed field of every original scan statistic.",
            "Synthetic horizons are independently chosen between 1024 and the original 20000-step cap; their distribution is not an observed stopping-time estimate.",
            "Only the 11 pathway-case tasks receive probe grids, using the selected NPZ dimensions.",
            "Additional analysis revisions contain independently perturbed synthetic arrays; no dataset-wide constant padding is used.",
        ],
    }


def _scalars(metadata, *, identifier, origin, mode, name, analysis_id):
    parameters = metadata["HKParams"]
    return {
        "_id": identifier,
        "origin": origin,
        "mode": mode,
        "analysis_id": analysis_id,
        "name": name,
        "recsys_type": metadata["RecsysFactoryType"],
        "decay": parameters["Influence"],
        "rewiring": parameters["RewiringRate"],
        "repost_rate": parameters["RepostRate"],
        "tolerance": parameters["Tolerance"],
        "post_retain_count": metadata["PostRetainCount"],
        "complete": True,
        "stale": False,
    }


def _columns(endpoints):
    """Transpose actual scalar observation fields without changing their meanings."""
    keys = sorted({key for endpoint in endpoints for key in endpoint})
    result = {}
    for key in keys:
        values = [point.get(key) for point in endpoints]
        if values and all(isinstance(value, dict) for value in values):
            result[key] = _columns(values)
        elif all(value is None or isinstance(value, (bool, int, float)) for value in values):
            result[key] = np.array(
                [np.nan if value is None else value for value in values],
                dtype=np.float64 if any(value is None or isinstance(value, float) for value in values) else np.int64,
            )
        else:
            result[key] = values
    return result


def _flatten_arrays(values, prefix):
    arrays = {}
    for name, value in values.items():
        key = f"{prefix}.{name}" if prefix else name
        if isinstance(value, np.ndarray):
            arrays[key] = value
        elif isinstance(value, dict):
            arrays.update(_flatten_arrays(value, key))
        else:
            raise ValueError(f"non-array observation field in real corpus: {key}")
    return arrays


def _actual_arm(arm, prefix):
    return {
        **_flatten_arrays(_columns(arm["endpoints"]), prefix),
        f"{prefix}.final_opinions": np.asarray(arm["final_opinions"], dtype=np.float64),
    }


@lru_cache(maxsize=1)
def _actual_plan(serialized):
    return parse_plan(json.loads(serialized))


def _actual_document(index, sources):
    task_id = sources["actual_ids"][index]
    plan_source = sources["provenance"]["actual_plan"]
    if _sha(plan_source["path"]) != plan_source["sha256"]:
        raise ValueError("actual corpus source plan changed after inventory")
    plan = _actual_plan(json.dumps(sources["actual_plan"], sort_keys=True))
    task = next(task for task in plan.tasks if task.id == task_id)
    with StudyStore(sources["actual_study"], readonly=True) as store:
        saved = store.get_task(task, plan)
    envelope = None if saved is None else to_wire(saved)
    if envelope is None or _identity(envelope) != sources["provenance"]["actual_records"][index]["document_sha256"]:
        raise ValueError(f"actual corpus source changed after inventory: {task_id}")
    result = envelope["result"]
    metadata = deepcopy(sources["actual_tasks"][task_id]["metadata"])
    analysis_id = "actual-staged-summary-transform-v1"
    identifier = _identity(["actual-staged", task_id, analysis_id])
    payload = _actual_arm(result["reference"], "reference")
    raw_paths = [result["reference"]["raw_record"]]
    for phase, stage in result.get("stages", {}).items():
        for arm, value in stage["arms"].items():
            payload.update(_actual_arm(value, f"stages.{phase}.{arm}"))
        raw_paths.extend(value["raw_record"] for value in stage["arms"].values())
    return {
        **_scalars(
            metadata,
            identifier=identifier,
            origin="actual-staged-summary",
            mode="staged",
            name=task_id,
            analysis_id=analysis_id,
        ),
        "metadata": metadata,
        "protocol": deepcopy(sources["actual_protocol"]),
        "source": {
            "kind": "actual_exported_summary",
            "record": deepcopy(sources["provenance"]["actual_records"][index]),
            "plan_sha256": sources["provenance"]["actual_plan"]["sha256"],
            "task_fingerprint": envelope["task_fingerprint"],
            "raw_records_not_loaded": raw_paths,
            "transform": "numeric observation columns and final opinions; terminal/RNG metadata stays in source export",
        },
        "payload": payload,
    }


def _curve(generator, points, *, positive=False):
    time = np.linspace(0, 1, points)
    start, end = generator.uniform(0.05, 0.9, 2)
    rate = generator.uniform(1.5, 7)
    curve = start + (end - start) * (1 - np.exp(-rate * time)) / (1 - np.exp(-rate))
    for frequency in (1, 2, 4):
        curve += generator.normal(0, 0.018) * np.sin(frequency * np.pi * time + generator.uniform(-np.pi, np.pi))
    curve += generator.normal(0, 0.001, points)
    return np.asarray(np.maximum(curve, 0) if positive else curve, dtype=np.float64)


def _synthetic_source(template, task_id, revision):
    source = deepcopy(template)
    source["directory"] = f"synthetic-benchmark://{task_id}/revision-{revision}"
    source["synthetic"] = True
    source["identity_method"] = "synthetic layout modeled on the measured raw-file manifest; files do not exist"
    source["fingerprint"] = _identity([CORPUS_REVISION, task_id, revision, "source"])
    for ordinal, file in enumerate(source.get("files", [])):
        if "sha256" in file:
            file["sha256"] = _identity([task_id, revision, ordinal])
    return source


def _synthetic_document(index, sources):
    revision, task_index = divmod(index, FULL_PAPER_COUNT)
    task = sources["tasks"][task_index]
    generator = np.random.default_rng(np.random.SeedSequence([CORPUS_SEED, task_index, revision]))
    length = int(generator.choice(sources["lengths"], p=sources["length_probabilities"]))
    horizon = int(generator.integers(1024, 20001))
    steps = np.unique(np.linspace(0, horizon, length).astype(np.int64))
    length = len(steps)
    metadata = deepcopy(task["metadata"])
    centers = generator.uniform(-0.95, 0.95, int(generator.integers(1, 6)))
    terminal = generator.choice(centers, sources["final_opinion_size"])
    terminal += generator.normal(0, 0.001, len(terminal))
    payload = {
        "x_indices": steps,
        **{
            name: _curve(generator, length, positive=True)
            for name in (
                "p_index",
                "g_index",
                "h_index",
                "rho_edge",
                "rho_post",
                "legacy_p_index",
                "legacy_g_index",
                "legacy_h_index",
                "corrected_post_h_index",
                "mean_vars_smpl",
            )
        },
        "x_mean_vars": steps.copy(),
        "opinion_diff_seg_mean": generator.uniform(0.01, 0.3, 5).astype(np.float64),
        "opinion_diff_seg_std": generator.uniform(0.01, 0.1, 5).astype(np.float64),
        "final_opinions": np.sort(np.clip(terminal, -1, 1)).astype(np.float64),
    }
    if task["mode"] == "pathway_cases":
        probe = {}
        # Source packs sort JSON keys; consume the RNG in that same stable order.
        for name in sorted(sources["probe_shapes"]):
            shape = sources["probe_shapes"][name]
            if len(shape) == 1:
                probe[name] = np.linspace(-1 if name == "x" else 0, 1, shape[0], dtype=np.float64)
            else:
                t, x = np.meshgrid(np.linspace(0, 1, shape[0]), np.linspace(-1, 1, shape[1]), indexing="ij")
                probe[name] = np.asarray(
                    generator.normal() * x + generator.normal() * t + generator.normal(0, 0.005, shape),
                    dtype=np.float64,
                )
        payload.update({f"force_probe.{name}": value for name, value in probe.items()})
    analysis_id = f"synthetic-analysis-revision-{revision + 3}"
    origin = f"synthetic-paper-{task['mode']}"
    protocol = deepcopy(sources["schema"]["protocol"])
    protocol.update(benchmark_synthetic=True, corpus_seed=CORPUS_SEED, analysis_revision=revision + 3)
    protocol["verification"] = "synthetic storage corpus; no simulation or scientific validation"
    return {
        **_scalars(
            metadata,
            identifier=_identity([origin, task["id"], analysis_id]),
            origin=origin,
            mode=task["mode"],
            name=task["id"],
            analysis_id=analysis_id,
        ),
        "metadata": metadata,
        "protocol": protocol,
        "source": _synthetic_source(sources["schema"]["source"], task["id"], revision),
        "payload": payload,
    }


def document_at(index, profile="full_paper", *, sources=None):
    """Regenerate one document independently of iteration/worker scheduling."""
    if profile not in PROFILES:
        raise ValueError(f"unknown corpus profile: {profile}")
    sources = load_sources() if sources is None else sources
    count = (
        len(sources["actual_ids"])
        if profile == "actual_available"
        else FULL_PAPER_COUNT * (2 if profile == "versioned_2x" else 1)
    )
    if type(index) is not int or not 0 <= index < count:
        raise IndexError(f"document index must be in [0,{count})")
    return _actual_document(index, sources) if profile == "actual_available" else _synthetic_document(index, sources)


def iter_documents(profile="full_paper", limit=None, *, sources=None):
    sources = load_sources() if sources is None else sources
    count = get_profile(profile, sources=sources)["count"]
    if limit is not None:
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be a nonnegative integer")
        count = min(count, limit)
    for index in range(count):
        yield document_at(index, profile, sources=sources)
