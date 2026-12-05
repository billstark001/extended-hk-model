"""Select frozen bridge observations and export portable analysis tables.

Native qualification and aggregate integration belong to ehk.bridges; survival
estimators belong to common.  This module chooses the study windows, channels
and fixed-cell mixtures.  It never reads the source simulation directories.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from itertools import groupby
from pathlib import Path
from typing import Any, Hashable, Iterable, Iterator, Mapping, Sequence

import numpy as np

from common.experiments.plans import freeze_manifest
from common.experiments.progress import Progress
from common.io.json import atomic_json, fingerprint, sha
from common.io.paths import path_variants, reject_output_overlap
from common.io.references import portable_path, resolve_path
from common.statistics import box_summary
from common.storage.tables import RowTables
from ehk.bridges.types import Scope, Weighting
from experiments.paper.reposting.natural_evolution.design import reviewed_source_changes
from experiments.paper.reposting.natural_evolution.figure_style import CHANNELS

IDENTITY_FIELDS = (
    "id",
    "run_id",
    "dataset",
    "replicate",
    "alpha",
    "q",
    "p",
    "policy",
    "parameter_cell",
    "region",
    "pathway",
)
BOX_FIELDS = ("policy", "channel", "scope", "window_kind", "horizon", "tau", "weighting", "entry_class", "metric")
PRIMARY_METRICS = ("mean_count", "loss_intensity", "regeneration_intensity", "rmst")
ANALYSIS_SCHEMA = 2
TABLES = ("run_metrics", "run_windows", "survival_curves", "box_summaries", "opinion_post", "coverage")
# Bump this when per-run selection, status semantics or numerical generation
# changes. Reporting, storage resource fixes and aggregate boxes do not change it.
RAW_STATISTICS_VERSION = 1
LEGACY_RAW_PRODUCERS = {"46b98fe65acaa14a7070403e8240f800c813b574bfdb4e93ec3fd99b9b42396f"}
# Frozen Figure 4 records retain their original source-map keys and hashes.
# This is a read-only data contract, not an import or executable compatibility route.
PUBLISHED_COLLECTION_SOURCE = "experiments/paper/bridge_dynamics/study.py"
PUBLISHED_COLLECTION_SHA256 = "1bb3192756f38d5078ad9bad8c136d825a8ba4e3b9c2db1a80d453639cefb9c1"
RAW_DEPENDENCIES = (
    "src/common/survival.py",
    "src/ehk/bridges/episodes.py",
    "src/ehk/bridges/statistics.py",
    "src/ehk/bridges/types.py",
    "src/ehk/micro/bridge_collection.py",
    "experiments/paper/reposting/natural_evolution/study.py",
)
METRIC_DIMENSIONS = ("channel", "scope", "window_kind", "horizon", "tau", "weighting", "entry_class", "metric")


def _analysis_sources() -> dict[str, str]:
    """Bind the estimator actually used, independently of collection-time code."""
    import common.experiments.progress
    import common.io.json
    import common.io.paths
    import common.statistics
    import common.storage.tables
    import common.survival
    import ehk.bridges.episodes
    import ehk.bridges.statistics
    import ehk.bridges.store
    import ehk.bridges.types
    import ehk.micro.bridge_collection
    from experiments.paper.reposting.natural_evolution import study

    modules = (
        common.io.json,
        common.io.paths,
        common.statistics,
        common.storage.tables,
        common.survival,
        common.experiments.progress,
        ehk.bridges.episodes,
        ehk.bridges.statistics,
        ehk.bridges.store,
        ehk.bridges.types,
        ehk.micro.bridge_collection,
        study,
    )
    root = Path(__file__).resolve().parents[4]
    files = [Path(__file__).resolve()]
    for module in modules:
        filename = module.__file__
        if filename is None:
            raise ValueError("analysis dependency has no inspectable source: " + module.__name__)
        files.append(Path(filename).resolve())
    return {path.relative_to(root).as_posix(): sha(path) for path in files}


def _phase(label: str, identifiers: Sequence[str], *, groups: Mapping[str, Hashable] | None = None) -> Progress:
    """Reporting policy only; timing, throughput and ETA belong to Progress."""
    return Progress(
        len(identifiers),
        identifiers=identifiers,
        groups=groups,
        concurrency=1,
        label="bridge analyze/" + label,
        interval=10,
        min_interval=1,
        stream=sys.stderr,
    )


@contextmanager
def _unit(meter: Progress, identifier: str) -> Iterator[None]:
    meter.event(identifier, "running")
    try:
        yield
    except BaseException:
        meter.event(identifier, "failed")
        raise
    else:
        meter.event(identifier, "complete")


def _identity(task: Mapping[str, Any]) -> dict[str, Any]:
    return {field: task.get(field, "Unknown" if field == "pathway" else None) for field in IDENTITY_FIELDS}


def _protected_inputs(
    study: Path, tasks: Iterable[Mapping[str, Any]], selection: Mapping[str, Any] | None = None
) -> list[dict[str, str]]:
    """Carry write-protection policy into a portable, offline analysis binding."""
    records: dict[tuple[str, str], dict[str, str]] = {}

    def remember(value: Any, kind: str, reason: str) -> None:
        if not isinstance(value, (str, Path)) or not str(value):
            raise ValueError("protected input has no usable path")
        try:
            resolved = resolve_path(value, base=study)
        except ValueError as error:
            if not str(error).startswith("foreign absolute path needs EHK_PATH_MAP:"):
                raise
            # A foreign old volume is provenance, not a local output address.
            # Offline analysis does not require it to be mounted or guessed.
            records[(str(value), kind)] = dict(path=str(value), kind=kind, reason=reason, unresolved_foreign=True)
            return
        for path in path_variants(resolved):
            key = (str(path), kind)
            records[key] = dict(path=str(path), kind=kind, reason=reason)

    for name in ("runs", "discovery", "runtime", "control", "retired_attempts"):
        remember(study / name, "directory", "owned_collection_" + name)
    if selection is not None:
        if not isinstance(selection, Mapping):
            raise ValueError("invalid frozen source selection")
        remember(selection.get("run_root"), "directory", "selected_run_root")
        remember(selection.get("primary_database"), "file", "primary_statistics_database")
    for task in tasks:
        remember(task["source"], "directory", "simulation_source")
        primary = task.get("primary_reference", {})
        if primary.get("database") is not None:
            remember(primary["database"], "file", "primary_statistics_database")
    return [records[key] for key in sorted(records)]


def _finite(value: Any) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _directory(study: Path, task: Mapping[str, Any]) -> Path:
    identifier = task["id"]
    if not isinstance(identifier, str) or Path(identifier).name != identifier or identifier in (".", ".."):
        raise ValueError("task ID must be a single path component")
    path = (study / "runs" / identifier).resolve()
    if not path.is_relative_to((study / "runs").resolve()):
        raise ValueError("task directory escapes the study")
    return path


def _completion(study: Path, manifest: Mapping[str, Any], task: Mapping[str, Any]) -> tuple[str, dict[str, Any] | None]:
    directory = _directory(study, task)
    path = directory / "completion.json"
    if not path.exists():
        return ("preparation_failed" if task.get("preparation_status") == "failed" else "missing"), None
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("schema") != 1:
        raise ValueError("unsupported collection completion schema")
    if result.get("study_id") != manifest["study_id"] or result.get("task_id") != task["id"]:
        raise ValueError("completion belongs to a different frozen study/task")
    if result.get("source_fingerprint") != task["source_fingerprint"]:
        raise ValueError("completion source differs from frozen selection")
    if result.get("status") == "unavailable":
        if (
            task.get("preparation_status") != "failed"
            or task.get("source_fingerprint") != ""
            or not task.get("preparation_error")
            or result.get("error") != task["preparation_error"]
        ):
            raise ValueError("unavailable completion does not match frozen preparation failure")
        return "unavailable", result
    if task.get("preparation_status") == "failed" and result.get("status") == "complete":
        raise ValueError("failed preparation cannot certify a complete measurement")
    if result.get("status") != "complete":
        if result.get("status") not in ("failed", "missing", "interrupted"):
            raise ValueError("unknown collection completion state")
        return str(result["status"]), result
    metadata = directory / "metadata.json"
    if result.get("metadata_sha256") != sha(metadata):
        raise ValueError("collection metadata differs from completion")
    for key in ("alpha", "q", "p", "policy", "history"):
        if key in result.get("scientific_params", {}) and result["scientific_params"][key] != task.get(key):
            raise ValueError("completion scientific parameters differ from selected task")
    return "complete", result


def _empty_rows(task, state, channels, horizons, taus, scopes=("union",)):
    """Retain a selected run even when no numerical observation is available."""
    rows = []
    for scope in scopes:
        rows.extend(_empty_scope_rows(task, state, channels, horizons, taus, scope))
    return rows


def _empty_scope_rows(task, state, channels, horizons, taus, scope):
    rows = []
    for window_kind, horizon in [("epoch_age", h) for h in horizons] + [("absolute", 128)]:
        common = dict(
            _identity(task),
            collection_status=state,
            channel=None,
            scope="union",
            window_kind=window_kind,
            horizon=horizon,
            start=None,
            end=None,
            observed_native_rounds=None,
            epoch=None,
            group_ids=None,
            side=None,
            termination_reason=None,
            unknown_holder_rounds=None,
        )
        common["scope"] = scope
        for channel in channels:
            status = "unavailable_channel_side" if scope in ("side0", "side1") and channel == "U" else state
            for metric in (
                "mean_count",
                "loss_intensity",
                "regeneration_intensity",
                "loss_frequency",
                "regeneration_frequency",
                "formation_frequency",
            ):
                rows.append(
                    dict(
                        common,
                        channel=channel,
                        metric=metric,
                        value=None,
                        status=status,
                        tau=None,
                        weighting=None,
                        entry_class=None,
                        lower=None,
                        upper=None,
                    )
                )
            for entry in ("onset_known", "initial_residual", "formation", "regeneration"):
                for weighting in ("holder", "episode"):
                    for tau in taus:
                        rows.append(
                            dict(
                                common,
                                channel=channel,
                                metric="rmst",
                                value=None,
                                status=status,
                                tau=tau,
                                weighting=weighting,
                                entry_class=entry,
                                lower=None,
                                upper=None,
                            )
                        )
    return rows


def _measure_task(store, task, horizons, taus, channels, scopes):
    from ehk.bridges import Profile

    rows: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    exposures: list[dict[str, Any]] = []
    union = Profile.from_store(store, "U", scope="union").first_epoch()
    pair_rows = (
        list(store.summaries(channel="U", scope="pair", side=None)) if any(scope != "union" for scope in scopes) else []
    )
    pair = min(pair_rows, key=lambda row: (row["start"], tuple(row["group_ids"]), row["epoch"])) if pair_rows else None
    for scope in scopes:
        reference = union.summaries[0] if scope == "union" and union is not None else pair if scope != "union" else None
        if reference is None:
            rows.extend(_empty_rows(task, "no_core_pair", channels, horizons, taus, scopes=(scope,)))
            continue
        side = int(scope[-1]) if scope in ("side0", "side1") else None
        measured_channels = tuple(channel for channel in channels if side is None or channel != "U")
        if side is not None and "U" in channels:
            rows.extend(_empty_rows(task, "complete", ("U",), horizons, taus, scopes=(scope,)))
        measured = _measure_reference(store, task, reference, horizons, taus, measured_channels, scope, side)
        for target, selected in zip((rows, curves, exposures), measured):
            target.extend(selected)
    return rows, curves, exposures


def _measure_reference(store, task, reference, horizons, taus, channels, scope, side):
    from ehk.bridges import analyze_window

    native_scope: Scope = "union" if scope == "union" else "pair"
    epoch_start, epoch_end = int(reference["start"]), int(reference["end"])
    windows = [("epoch_age", h, epoch_start, min(epoch_start + h, epoch_end)) for h in horizons]
    windows.append(("absolute", 128, max(0, epoch_start), min(128, epoch_end)))
    rows: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    exposures: list[dict[str, Any]] = []
    weightings: tuple[Weighting, ...] = ("holder", "episode")
    for window_kind, horizon, start, end in windows:
        end = max(start, end)
        common = dict(
            _identity(task),
            collection_status="complete",
            scope=scope,
            window_kind=window_kind,
            horizon=horizon,
            start=start,
            end=end,
            epoch=reference["epoch"],
            group_ids=json.dumps(reference.get("group_ids")),
            side=side,
            termination_reason=reference.get("reason", reference.get("end_reason")),
        )
        for channel in channels:
            for weighting in weightings:
                measured = analyze_window(
                    store,
                    channel,
                    start,
                    end,
                    scope=native_scope,
                    epoch=reference["epoch"],
                    group_ids=reference.get("group_ids"),
                    side=side,
                    taus=tuple(taus),
                    weighting=weighting,
                )
                window = measured["window"]
                base = dict(
                    common,
                    channel=channel,
                    observed_native_rounds=window.get("observed_native_rounds", 0),
                    unknown_holder_rounds=window.get("unknown_holder_rounds", 0),
                )
                if weighting == "holder":
                    exposures.append(
                        dict(
                            base,
                            **{key: value for key, value in window.items() if key not in base},
                            episode_counts=json.dumps(measured.get("episodes", {}), sort_keys=True),
                        )
                    )
                    unknown = window.get("unknown_holder_rounds", 0)
                    metrics = {
                        "mean_count": window.get("mean_count"),
                        "loss_intensity": window.get("losses_conditional_per1000"),
                        "regeneration_intensity": window.get("regenerations_conditional_per1000"),
                        "loss_frequency": window.get("losses_per1000_rounds"),
                        "regeneration_frequency": window.get("regenerations_per1000_rounds"),
                        "formation_frequency": window.get("formations_per1000_rounds"),
                    }
                    for metric, value in metrics.items():
                        status = (
                            "estimated"
                            if value is not None
                            else (
                                "unknown_exposure"
                                if metric == "mean_count" and unknown
                                else "no_exposure"
                                if not window.get("observed_native_rounds")
                                else "zero_risk"
                            )
                        )
                        lower = window.get("mean_count_lower") if metric == "mean_count" else None
                        W = window.get("observed_native_rounds", 0)
                        upper = (
                            (window.get("active_holder_rounds", 0) + unknown) / W
                            if W and metric == "mean_count"
                            else None
                        )
                        rows.append(
                            dict(
                                base,
                                metric=metric,
                                value=value,
                                status=status,
                                tau=None,
                                weighting=None,
                                entry_class=None,
                                lower=lower,
                                upper=upper,
                            )
                        )
                for entry, summaries in (
                    ("onset_known", measured["survival"]),
                    ("initial_residual", measured["residual_survival"]),
                ):
                    for result in summaries:
                        fields = {
                            key: value for key, value in result.items() if key not in ("rmst", "status", "weighting")
                        }
                        rows.append(
                            dict(
                                base,
                                **fields,
                                metric="rmst",
                                value=result["rmst"],
                                status=result["status"],
                                weighting=weighting,
                                entry_class=entry,
                            )
                        )
                for entry, selected_curves in (
                    ("onset_known", measured["curves"]),
                    ("initial_residual", measured["residual_curves"]),
                ):
                    curves.extend(
                        dict(base, **point, weighting=weighting, entry_class=entry) for point in selected_curves
                    )
                for entry in ("formation", "regeneration"):
                    for result in measured["entry_survival"][entry]:
                        fields = {
                            key: value for key, value in result.items() if key not in ("rmst", "status", "weighting")
                        }
                        rows.append(
                            dict(
                                base,
                                **fields,
                                metric="rmst",
                                value=result["rmst"],
                                status=result["status"],
                                weighting=weighting,
                                entry_class=entry,
                            )
                        )
                    curves.extend(
                        dict(base, **point, weighting=weighting, entry_class=entry)
                        for point in measured["entry_curves"][entry]
                    )
    return rows, curves, exposures


def summarize_boxes(rows: Iterable[Mapping[str, Any]], tasks: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Prepare cell boxes and equal-cell mixtures; missing cells stay visible."""
    rows = list(rows)
    planned_cells: dict[str, set[str]] = defaultdict(set)
    for task in tasks:
        planned_cells[task["policy"]].add(task["parameter_cell"])
    groups: dict[tuple, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["metric"] not in PRIMARY_METRICS:
            continue
        for level, cell in (("cell", row["parameter_cell"]), ("equal_cell", "all")):
            for pathway in ("all", row.get("pathway", "Unknown")):
                key = (level, cell, pathway, row["p"], *(row.get(field) for field in BOX_FIELDS))
                groups[key].append(row)
    summaries = []
    for key, block in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        level, cell, pathway, p, *dimensions = key
        identity = dict(zip(BOX_FIELDS, dimensions))
        valid = [row for row in block if _finite(row.get("value"))]
        by_cell: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in valid:
            by_cell[str(row["parameter_cell"])].append(row)
        expected = planned_cells[str(identity["policy"])] if level == "equal_cell" else {str(cell)}
        missing_cells = sorted(expected - by_cell.keys())
        estimable = not missing_cells
        weights = [1.0 / len(by_cell[str(row["parameter_cell"])]) for row in valid] if level == "equal_cell" else None
        stats = box_summary([row["value"] for row in valid], weights=weights) if estimable else box_summary([])
        status_counts = Counter(str(row.get("status")) for row in block if not _finite(row.get("value")))
        summaries.append(
            dict(
                level=level,
                parameter_cell=cell,
                pathway=pathway,
                p=p,
                **identity,
                **stats,
                selected_n=len(block),
                valid_n=len(valid),
                na_n=len(block) - len(valid),
                cells_expected=len(expected),
                cells_supported=len(by_cell),
                missing_cells=json.dumps(missing_cells),
                status="estimated" if estimable else "missing_cell_support",
                na_reasons=json.dumps(dict(status_counts), sort_keys=True),
                quantile_method="weighted_empirical_left" if level == "equal_cell" else "linear_type7",
            )
        )
    return summaries


def opinion_post_contrasts(rows):
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    fields = ("id", "scope", "window_kind", "horizon", "tau", "weighting", "entry_class", "metric")
    for row in rows:
        if row["channel"] in ("O", "P"):
            grouped[tuple(row.get(key) for key in fields)][row["channel"]] = row
    output = []
    for block in grouped.values():
        opinion, post = block.get("O"), block.get("P")
        if opinion is None or post is None:
            raise ValueError("O/P analysis grids differ")
        complete = _finite(opinion["value"]) and _finite(post["value"])
        if (
            opinion["p"] == 0
            and complete
            and not math.isclose(opinion["value"], post["value"], rel_tol=1e-12, abs_tol=1e-12)
        ):
            raise ValueError("p=0 opinion/post analysis identity failed")
        output.append(
            dict(
                **{key: opinion.get(key) for key in (*IDENTITY_FIELDS, *fields[1:])},
                opinion_value=opinion["value"],
                post_value=post["value"],
                post_minus_opinion=post["value"] - opinion["value"] if complete else None,
                opinion_status=opinion["status"],
                post_status=post["status"],
                p0_identity_check=("equal" if complete else "not_comparable")
                if opinion["p"] == 0
                else "not_applicable",
                comparison="within-run channels; not a paired-p intervention",
            )
        )
    return output


def _coverage(rows):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row.get(key) for key in ("policy", "parameter_cell", "p", *BOX_FIELDS[1:]))
        groups[key].append(row)
    fields = ("policy", "parameter_cell", "p", *BOX_FIELDS[1:])
    return [
        dict(
            zip(fields, key),
            selected_n=len(block),
            valid_n=sum(_finite(r["value"]) for r in block),
            statuses=json.dumps(dict(Counter(r["status"] for r in block)), sort_keys=True),
        )
        for key, block in groups.items()
    ]


def _validate_metric_run(rows, task, state, channels, horizons, taus, scopes):
    """Check the declared per-run grid without rerunning any numerical estimator."""
    expected = {
        tuple(row.get(field) for field in METRIC_DIMENSIONS)
        for row in _empty_rows(task, state, channels, horizons, taus, scopes=scopes)
    }
    observed = set()
    group_keys = set()
    identity = _identity(task)
    unavailable = {"no_core_pair", "unavailable_channel_side"}
    missing_fields = (
        "value",
        "lower",
        "upper",
        "start",
        "end",
        "observed_native_rounds",
        "epoch",
        "group_ids",
        "side",
        "termination_reason",
        "unknown_holder_rounds",
        "n_episodes",
        "n_holders",
        "n_events",
        "n_censored",
        "n_left_censored",
        "support",
    )
    for row in rows:
        key = tuple(row.get(field) for field in METRIC_DIMENSIONS)
        if key not in expected or key in observed:
            raise ValueError("reused run metrics contain extra or duplicate grid rows: " + task["id"])
        observed.add(key)
        group_keys.add(tuple(row.get(field) for field in (*BOX_FIELDS, "p")))
        if any(row.get(field) != value for field, value in identity.items()):
            raise ValueError("reused run metric identity differs from the frozen task: " + task["id"])
        side_u = row["scope"] in ("side0", "side1") and row["channel"] == "U"
        collection_status, status = row.get("collection_status"), row.get("status")
        if state != "complete":
            allowed_status = "unavailable_channel_side" if side_u else state
            if collection_status != state or status != allowed_status:
                raise ValueError("reused unavailable status differs from fresh authentication: " + task["id"])
        elif collection_status not in ("complete", "no_core_pair"):
            raise ValueError("reused completed run has an invalid collection status: " + task["id"])
        elif side_u and status != "unavailable_channel_side":
            raise ValueError("reused U side must retain its unsupported status: " + task["id"])
        elif collection_status == "no_core_pair" and status not in unavailable:
            raise ValueError("reused no-domain run has a numerical status: " + task["id"])
        if (
            status == "unavailable_channel_side"
            and not side_u
            or status == "no_core_pair"
            and collection_status != "no_core_pair"
        ):
            raise ValueError("reused unavailability status disagrees with its domain/channel: " + task["id"])
        if state != "complete" or status in unavailable:
            if any(row.get(field) is not None for field in missing_fields):
                raise ValueError("reused unavailable statistics must remain NA: " + task["id"])
            continue
        allowed = (
            {"estimated", "no_episodes", "insufficient_followup"}
            if row["metric"] == "rmst"
            else {"estimated", "unknown_exposure", "no_exposure", "zero_risk"}
        )
        if status not in allowed:
            raise ValueError("reused statistics have an unknown numerical status: " + task["id"])
        value = row.get("value")
        if status == "estimated" and (not _finite(value) or value < 0) or status != "estimated" and value is not None:
            raise ValueError("reused value disagrees with its estimated/NA status: " + task["id"])
        expected_side = int(row["scope"][-1]) if row["scope"] in ("side0", "side1") else None
        if row.get("side") != expected_side:
            raise ValueError("reused statistics have an inconsistent directional scope: " + task["id"])
        if (
            row["metric"] == "rmst"
            and value is not None
            and value > row["tau"]
            and not math.isclose(value, row["tau"], rel_tol=1e-12, abs_tol=1e-12)
        ):
            raise ValueError("reused RMST exceeds its restriction horizon: " + task["id"])
    if observed != expected:
        raise ValueError("reused run metrics have an incomplete grid: " + task["id"])
    return group_keys


def _validate_reused_auxiliary(store, selected):
    required = {
        "run_windows": (
            "channel",
            "scope",
            "window_kind",
            "horizon",
            "start",
            "end",
            "epoch",
            "observed_native_rounds",
            "active_holder_rounds",
            "unknown_holder_rounds",
        ),
        "survival_curves": (
            "channel",
            "scope",
            "window_kind",
            "horizon",
            "weighting",
            "entry_class",
            "time",
            "risk_weight",
            "event_weight",
            "censor_weight",
            "survival",
        ),
        "opinion_post": (
            "scope",
            "window_kind",
            "horizon",
            "tau",
            "weighting",
            "entry_class",
            "metric",
            "opinion_value",
            "post_value",
            "opinion_status",
            "post_status",
        ),
    }
    present = {row[0] for row in store.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    with _phase("reuse-auxiliary", list(required)) as meter:
        for name, fields in required.items():
            with _unit(meter, name):
                if name not in present:
                    raise ValueError("reused statistics omit an auxiliary table: " + name)
                # Empty requested products have only their primary-key column.
                if not store.count(name):
                    continue
                if not set((*IDENTITY_FIELDS, *fields)).issubset(store.columns(name)):
                    raise ValueError("reused auxiliary table has an incompatible schema: " + name)
                identifiers = {row[0] for row in store.connection.execute(f'SELECT DISTINCT id FROM "{name}"')}
                if not identifiers.issubset(selected):
                    raise ValueError("reused auxiliary table contains an unknown task: " + name)


def _quiescent_source(source):
    for suffix in ("-wal", "-journal"):
        sidecar = source / ("analysis.sqlite" + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError("reused statistics require a quiescent SQLite source without a live journal")


def _validate_reuse(source, binding, states, channels, horizons, taus, scopes):
    """Adopt explicitly local, hash-identified raw statistics, never an unsigned receipt."""
    _quiescent_source(source)
    filenames = ("analysis_manifest.json", "analysis.sqlite")
    hashes = {}
    with _phase("reuse-source-hash", filenames) as meter:
        for name in filenames:
            with _unit(meter, name):
                hashes[name] = sha(source / name)
    original = json.loads((source / "analysis_manifest.json").read_text(encoding="utf-8"))
    if original.get("schema") != ANALYSIS_SCHEMA or original.get("storage") != "sqlite-row-tables":
        raise ValueError("reused statistics require derived row-table schema 2")
    fields = (
        "study_sha256",
        "study_id",
        "source_snapshot",
        "horizons",
        "taus",
        "channels",
        "analysis_scopes",
        "preliminary",
        "allow_unavailable",
    )
    if any(fingerprint(original.get(field)) != fingerprint(binding.get(field)) for field in fields):
        raise ValueError("reused statistics differ from the freshly authenticated study/window snapshot")
    old_sources, new_sources = original.get("source_sha256", {}), binding["source_sha256"]
    published_layout = "experiments/paper/bridge_dynamics/analysis.py" in old_sources
    producer_key = (
        "experiments/paper/bridge_dynamics/analysis.py"
        if published_layout
        else "experiments/paper/reposting/natural_evolution/analysis.py"
    )
    producer = old_sources.get(producer_key)
    version = original.get("raw_statistics_version")
    if version is None:
        if producer not in LEGACY_RAW_PRODUCERS:
            raise ValueError("reused statistics have an unrecognized legacy raw producer")
    elif type(version) is not int or version != RAW_STATISTICS_VERSION:
        raise ValueError("reused statistics use an incompatible raw-statistics contract")
    if (
        not isinstance(producer, str)
        or len(producer) != 64
        or any(character not in "0123456789abcdef" for character in producer)
    ):
        raise ValueError("reused statistics have no inspectable producer identity")
    dependencies = RAW_DEPENDENCIES
    if published_layout:
        if (
            producer not in LEGACY_RAW_PRODUCERS
            or old_sources.get(PUBLISHED_COLLECTION_SOURCE) != PUBLISHED_COLLECTION_SHA256
        ):
            raise ValueError("unrecognized published Figure 4 source contract")
        # Native collection facts are authenticated above. Its former study
        # orchestrator is pinned, while every numerical dependency must still match.
        dependencies = tuple(
            name for name in dependencies if name != "experiments/paper/reposting/natural_evolution/study.py"
        )
    reviewed_compatibility = reviewed_source_changes(
        {name: old_sources.get(name) for name in dependencies},
        {name: new_sources.get(name) for name in dependencies},
        label="numerical generator dependencies",
    )
    receipt_path = source / "analysis_receipt.json"
    receipt_status = "absent_unpublished_local"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        read_analysis_binding(source, receipt)
        if (
            receipt.get("status") != "passed"
            or receipt.get("files", {}).get("analysis.sqlite") != hashes["analysis.sqlite"]
        ):
            raise ValueError("reused statistics differ from their published receipt")
        receipt_status = "passed_receipt_authenticated"
    group_keys: set[tuple[Any, ...]] = set()
    planned = {task["id"]: (task, state) for task, state in states}
    seen = set()
    with RowTables(source / "analysis.sqlite", readonly=True, schema_version=ANALYSIS_SCHEMA) as store:
        required = set(
            (
                *IDENTITY_FIELDS,
                *METRIC_DIMENSIONS,
                "collection_status",
                "status",
                "value",
                "lower",
                "upper",
                "start",
                "end",
                "epoch",
                "group_ids",
                "side",
                "observed_native_rounds",
                "unknown_holder_rounds",
            )
        )
        if not required.issubset(store.columns("run_metrics")):
            raise ValueError("reused run metrics have an incompatible schema")
        with _phase("reuse-validation", list(planned)) as meter:
            for identifier, selected in groupby(store.rows("run_metrics", order_by=("id",)), key=lambda row: row["id"]):
                if identifier not in planned:
                    raise ValueError("reused run metrics contain an unknown task")
                with _unit(meter, identifier):
                    task, state = planned[identifier]
                    group_keys.update(_validate_metric_run(selected, task, state, channels, horizons, taus, scopes))
                    seen.add(identifier)
            if seen != planned.keys():
                raise ValueError("reused run metrics omit selected tasks")
        _validate_reused_auxiliary(store, set(planned))
    provenance = dict(
        source_directory=str(source),
        manifest_sha256=hashes["analysis_manifest.json"],
        sqlite_sha256=hashes["analysis.sqlite"],
        raw_producer_sha256=producer,
        raw_statistics_version=RAW_STATISTICS_VERSION,
        legacy_producer=version is None,
        source_receipt=receipt_status,
        source_software=original.get("software"),
        validation="fresh study/snapshot and numerical dependencies; complete unique per-run metric grid; auxiliary schemas/task IDs; quiescent source hashes before/after backup",
        other_changed_sources=sorted(
            name
            for name in old_sources.keys() | new_sources.keys()
            if name not in RAW_DEPENDENCIES and old_sources.get(name) != new_sources.get(name)
        ),
        numerical_dependencies={name: old_sources[name] for name in dependencies},
        reviewed_source_compatibility_sha256=reviewed_compatibility,
        published_collection_source=(
            dict(path=PUBLISHED_COLLECTION_SOURCE, sha256=PUBLISHED_COLLECTION_SHA256) if published_layout else None
        ),
    )
    return provenance, group_keys


def _finish_analysis(output, tasks, group_keys):
    """One aggregate/export/hash tail for measured and explicitly reused statistics."""
    grouping = (*BOX_FIELDS, "p")
    with RowTables(output / "analysis.sqlite", schema_version=ANALYSIS_SCHEMA) as derived:
        for name in ("box_summaries", "coverage"):
            derived.reset(name)
        group_ids = [f"group:{index + 1}" for index in range(len(group_keys))]
        index_ids = ["index:grouping", "index:run_metrics", "index:box_summaries"]
        aggregate_ids = [index_ids[0], *group_ids, *index_ids[1:]]
        aggregate_groups = {
            identifier: "index" if identifier.startswith("index:") else "group" for identifier in aggregate_ids
        }
        with _phase("aggregate", aggregate_ids, groups=aggregate_groups) as meter:
            with _unit(meter, index_ids[0]):
                derived.index("run_metrics", grouping)
            source_rows = derived.rows("run_metrics", order_by=grouping)
            processed = 0
            for index, (_, selected) in enumerate(
                groupby(source_rows, key=lambda row: tuple(row.get(key) for key in grouping))
            ):
                with _unit(meter, group_ids[index]):
                    block = list(selected)
                    derived.append("box_summaries", summarize_boxes(block, tasks))
                    derived.append("coverage", _coverage(block))
                    processed += 1
            if processed != len(group_keys):
                raise ValueError("aggregate group coverage differs from the written run grid")
            for name in ("run_metrics", "box_summaries"):
                with _unit(meter, "index:" + name):
                    derived.index(
                        name, ("scope", "window_kind", "horizon", "metric", "tau", "weighting", "entry_class")
                    )
                    if name == "box_summaries":
                        derived.commit()
        table_rows = {}
        with _phase("export", TABLES) as meter:
            for name in TABLES:
                with _unit(meter, name):
                    table_rows[name] = derived.count(name)
                    derived.export_csv(name, output / f"{name}.csv")
    hashed_files = [
        output / "analysis_manifest.json",
        *sorted(path for path in output.iterdir() if path.suffix in (".csv", ".sqlite")),
    ]
    hashes = {}
    with _phase("hash", [path.name for path in hashed_files]) as meter:
        for path in hashed_files:
            with _unit(meter, path.name):
                hashes[path.name] = sha(path)
    return table_rows, hashes


def analyze(
    study_directory,
    output_directory,
    *,
    preliminary=False,
    allow_unavailable=False,
    reuse_statistics: Path | None = None,
):
    """Export a frozen collection snapshot; incomplete designs need an explicit flag."""
    from ehk.bridges import Reader
    from experiments.paper.reposting.natural_evolution.study import validate_native_collection

    study = resolve_path(study_directory, base=Path.cwd())
    output = Path(output_directory).resolve()
    source = resolve_path(reuse_statistics, base=Path.cwd()) if reuse_statistics is not None else None
    source_paths = path_variants(source) if source is not None else ()
    if source is not None:
        reject_output_overlap(output_directory, source_paths)
        if output.exists():
            raise ValueError("statistics reuse requires a new output directory")
    if any(
        parent.is_relative_to(candidate)
        for parent in path_variants(study_directory)
        for candidate in path_variants(output_directory)
    ):
        raise ValueError("analysis output must not equal or contain its study")
    manifest_path = study / "study.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or not isinstance(manifest.get("tasks"), list):
        raise ValueError("unsupported frozen bridge study")
    if fingerprint({key: value for key, value in manifest.items() if key != "manifest_sha256"}) != manifest.get(
        "manifest_sha256"
    ):
        raise ValueError("frozen bridge study body differs from its hash")
    tasks = manifest["tasks"]
    if len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("duplicate selected task identities")
    protected = _protected_inputs(study, tasks, manifest.get("source_selection"))
    reject_output_overlap(
        output_directory, (entry["path"] for entry in protected if not entry.get("unresolved_foreign"))
    )
    protocol = manifest.get("protocol", {})
    horizons = tuple(protocol.get("horizons", (64, 128, 256)))
    taus = tuple(protocol.get("taus", (8, 16, 32)))
    channels = tuple(protocol.get("channels", protocol.get("collection", {}).get("channels", CHANNELS)))
    scopes = tuple(protocol.get("analysis_scopes", ("union",)))
    if "union" not in scopes or any(scope not in ("union", "pair", "side0", "side1") for scope in scopes):
        raise ValueError("analysis scopes must include union and use explicit pair/side labels")
    if not {"U", "O", "P"}.issubset(channels):
        raise ValueError("primary U/O/P comparison requires all three channels")
    snapshots = []
    states = []
    identifiers = [task["id"] for task in tasks]
    with _phase("authenticate", identifiers) as meter:
        for task in tasks:
            with _unit(meter, task["id"]):
                state, completion = _completion(study, manifest, task)
                states.append((task, state))
                directory = _directory(study, task)
                snapshots.append(
                    dict(
                        task_id=task["id"],
                        status=state,
                        completion_sha256=sha(directory / "completion.json") if completion else None,
                        metadata_sha256=completion.get("metadata_sha256") if completion else None,
                    )
                )
    counts = Counter(state for _, state in states)
    unavailable = counts.get("unavailable", 0)
    measured = counts.get("complete", 0)
    explained = measured + (unavailable if allow_unavailable else 0)
    if explained != len(tasks) and not preliminary:
        raise ValueError(
            "study coverage is incomplete; explicitly allow certified unavailable sources or use preliminary=True"
        )
    unauthenticated = sum(task.get("preparation_status") == "failed" for task in tasks)
    partial_source = bool(unavailable or unauthenticated)
    binding = dict(
        schema=ANALYSIS_SCHEMA,
        storage="sqlite-row-tables",
        study_sha256=sha(manifest_path),
        study_id=manifest["study_id"],
        source_snapshot=snapshots,
        horizons=horizons,
        taus=taus,
        channels=channels,
        analysis_scopes=scopes,
        preliminary=bool(preliminary),
        allow_unavailable=bool(allow_unavailable),
        study_profile=manifest.get("profile"),
        source_cap=protocol.get("max_step"),
        raw_statistics_version=RAW_STATISTICS_VERSION,
        source_sha256=_analysis_sources(),
        path_schema=2,
        protected_inputs=protected,
        software=dict(python=platform.python_version(), numpy=np.__version__, sqlite=sqlite3.sqlite_version),
    )
    grouping = (*BOX_FIELDS, "p")
    group_keys: set[tuple[Any, ...]] = set()
    provenance = None
    if source is not None:
        provenance, group_keys = _validate_reuse(source, binding, states, channels, horizons, taus, scopes)
        provenance["source_directory"] = portable_path(source, base=output)
        binding["reused_statistics"] = provenance
        protected.extend(
            dict(path=str(path), kind="directory", reason="reused_statistics_source") for path in source_paths
        )
    output.mkdir(parents=True, exist_ok=True)
    binding["protected_inputs"] = [
        dict(row, path=portable_path(row["path"], base=output))
        for row in protected
        if not row.get("unresolved_foreign")
    ]
    historical = [
        dict(recorded_path=row["path"], kind=row["kind"], reason=row["reason"])
        for row in protected
        if row.get("unresolved_foreign")
    ]
    if historical:
        binding["legacy_provenance"] = dict(unresolved_protected_inputs=historical)
    freeze_manifest(output / "analysis_manifest.json", binding)
    if source is not None:
        assert provenance is not None
        with _phase("reuse-copy", ["analysis.sqlite"]) as meter, _unit(meter, "analysis.sqlite"):
            with RowTables(source / "analysis.sqlite", readonly=True, schema_version=ANALYSIS_SCHEMA) as original:
                original.backup(output / "analysis.sqlite")
            _quiescent_source(source)
            if (
                sha(source / "analysis_manifest.json") != provenance["manifest_sha256"]
                or sha(source / "analysis.sqlite") != provenance["sqlite_sha256"]
            ):
                raise ValueError("reused statistics source changed during validation or backup")
    else:
        statistic_groups = {
            task["id"]: ("measured", task["p"], task["policy"]) if state == "complete" else ("unavailable", state)
            for task, state in states
        }
        with RowTables(output / "analysis.sqlite", schema_version=ANALYSIS_SCHEMA) as derived:
            for name in TABLES:
                derived.reset(name)
            with _phase("statistics", identifiers, groups=statistic_groups) as meter:
                for task, state in states:
                    with _unit(meter, task["id"]):
                        if state != "complete":
                            run_rows = _empty_rows(task, state, channels, horizons, taus, scopes=scopes)
                            run_curves, run_exposures = [], []
                        else:
                            with Reader(_directory(study, task)) as store:
                                validate_native_collection(store, manifest, task, study=study)
                                run_rows, run_curves, run_exposures = _measure_task(
                                    store, task, horizons, taus, channels, scopes
                                )
                        derived.append("run_metrics", run_rows)
                        derived.append("run_windows", run_exposures)
                        derived.append("survival_curves", run_curves)
                        derived.append("opinion_post", opinion_post_contrasts(run_rows))
                        group_keys.update(tuple(row.get(key) for key in grouping) for row in run_rows)
                        derived.commit()
                        del run_rows, run_curves, run_exposures
    table_rows, hashes = _finish_analysis(output, tasks, group_keys)
    receipt = dict(
        schema=ANALYSIS_SCHEMA,
        storage="sqlite-row-tables",
        status="passed",
        study_id=manifest["study_id"],
        preliminary=bool(preliminary),
        allow_unavailable=bool(allow_unavailable),
        study_profile=manifest.get("profile"),
        source_cap=protocol.get("max_step"),
        measured_runs=measured,
        unavailable_runs=unavailable,
        unauthenticated_sources=unauthenticated,
        partial_source_coverage=partial_source,
        unresolved_runs=len(tasks) - measured - unavailable,
        selected_runs=len(tasks),
        collection_states=dict(counts),
        table_rows=table_rows,
        source_binding_sha256=hashes.pop("analysis_manifest.json"),
        files=hashes,
        statistics_reused=source is not None,
        reused_statistics=provenance,
        semantics="d/e known reference-domain exposure; f censored RMST, holder-weighted within run; equal cell mixtures; missing is not zero",
        source_simulations_read=False,
        new_simulations=False,
    )
    atomic_json(output / "analysis_receipt.json", receipt)
    return receipt


class AnalysisTables:
    """Authenticate once, then query indexed subsets without CSV expansion."""

    def __init__(self, directory):
        self.directory = resolve_path(directory, base=Path.cwd())
        self.receipt = json.loads((self.directory / "analysis_receipt.json").read_text(encoding="utf-8"))
        self.binding = read_analysis_binding(self.directory, self.receipt)
        if self.receipt.get("status") != "passed" or self.receipt.get("files", {}).get("analysis.sqlite") != sha(
            self.directory / "analysis.sqlite"
        ):
            raise ValueError("analysis table differs from its frozen receipt")
        self.store = RowTables(self.directory / "analysis.sqlite", readonly=True, schema_version=ANALYSIS_SCHEMA)
        self._verified: set[str] = set()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.store.__exit__(kind, value, traceback)

    def rows(self, table_name, *, filters=None):
        if table_name not in TABLES:
            raise ValueError("unknown derived table")
        if table_name not in self._verified:
            filename = table_name + ".csv"
            if self.receipt.get("files", {}).get(filename) != sha(self.directory / filename):
                raise ValueError("analysis table differs from its frozen receipt")
            self._verified.add(table_name)
        yield from self.store.rows(table_name, filters=filters)


def read_export(directory, table_name, *, filters=None, stream=False):
    """Read an authenticated SQL subset, optionally as a bounded iterator."""
    directory = resolve_path(directory, base=Path.cwd())
    receipt = json.loads((Path(directory) / "analysis_receipt.json").read_text(encoding="utf-8"))
    read_analysis_binding(directory, receipt)

    def iterate():
        with AnalysisTables(directory) as reader:
            yield from reader.rows(table_name, filters=filters)

    selected = iterate()
    return (selected if stream else list(selected)), receipt


def read_analysis_binding(directory, receipt):
    """Authenticate portable write protection before any consumer trusts it."""
    if receipt.get("schema") != ANALYSIS_SCHEMA or receipt.get("storage") != "sqlite-row-tables":
        raise ValueError("unsupported derived analysis schema; regenerate into a new analysis directory")
    directory = resolve_path(directory, base=Path.cwd())
    raw = (directory / "analysis_manifest.json").read_bytes()
    if receipt.get("source_binding_sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("analysis binding differs from its frozen receipt")
    binding = json.loads(raw)
    if binding.get("schema") != ANALYSIS_SCHEMA or binding.get("storage") != "sqlite-row-tables":
        raise ValueError("unsupported derived analysis binding schema")
    protected = binding.get("protected_inputs")
    if not isinstance(protected, list) or any(
        not isinstance(row, dict)
        or not isinstance(row.get("path"), str)
        or row.get("kind") not in ("file", "directory")
        for row in protected
    ):
        raise ValueError("analysis binding has invalid protected inputs")
    # Resolve only after authenticating the original bytes. This execution view
    # never rewrites the old binding or its receipt/hash chain.
    resolved, unavailable = [], []
    historical = [
        dict(row, path=row["recorded_path"])
        for row in binding.get("legacy_provenance", {}).get("unresolved_protected_inputs", [])
    ]
    for row in [*protected, *historical]:
        try:
            resolved.append(dict(row, path=str(resolve_path(row["path"], base=directory))))
        except ValueError as error:
            if not str(error).startswith("foreign absolute path needs EHK_PATH_MAP:"):
                raise
            unavailable.append(row)
    binding["protected_inputs"] = resolved
    binding["unresolved_protected_inputs"] = unavailable
    return binding
