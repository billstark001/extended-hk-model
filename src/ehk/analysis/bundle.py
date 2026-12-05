"""Authenticated portable summary bundles for independent recommendation studies."""

import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from common.experiments.lifecycle import session_lock
from common.io.json import atomic_json, sha
from common.io.references import portable_path
from common.storage.documents import DocumentStore, DocumentWriter
from ehk.analysis.storage import DATABASE, LOCATIONS, DatasetLocation, dataset_raw_root
from ehk.domain import BundleManifest, parse_dataclass

SCHEMA = 2


def _recover_data(output):
    current, backup = output / "data", output / ".previous-data"
    if not backup.exists():
        return
    if current.exists():
        manifest = parse_dataclass(BundleManifest, json.loads((current / "manifest.json").read_text()))
        if manifest.schema != SCHEMA or any(sha(current / name) != expected for name, expected in manifest.files.items()):
            raise ValueError("interrupted portable-data replacement requires inspection")
        shutil.rmtree(backup)
    else:
        backup.rename(current)


def export_bundle(dataset, output, *, read_study, analyze_study, require_complete=False):
    """Copy authenticated completed summaries, then calculate local figure tables."""
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if dataset == output or dataset in output.parents or output in dataset.parents:
        raise ValueError("the portable bundle must be separate from the source dataset")
    plan, records = read_study(dataset)
    if not records:
        raise ValueError("no completed recommendation arms")
    output.mkdir(parents=True, exist_ok=True)
    with session_lock(output / "runtime"):
        return _export_locked(dataset, output, plan, analyze_study=analyze_study, require_complete=require_complete)


def _export_locked(dataset, output, plan, *, analyze_study, require_complete):
    _recover_data(output)
    stage = Path(tempfile.mkdtemp(prefix=".export-", dir=output))
    try:
        study = stage / "study"
        study.mkdir(parents=True)
        shutil.copy2(dataset / "plan.json", study / "plan.json")
        with DocumentStore(dataset / DATABASE, readonly=True) as store:
            store.backup(study / DATABASE)
        with DocumentWriter(study / DATABASE) as store:
            # Encode against the final published anchor, not the temporary
            # .export directory which is renamed before readers see it.
            store.put(LOCATIONS, plan.plan_fingerprint, DatasetLocation(
                raw_root=portable_path(dataset_raw_root(dataset, plan), base=output / "data/study")))
            store.seal()
        binding = study / "runtime/binding.json"
        binding.parent.mkdir(parents=True)
        shutil.copy2(dataset / "runtime/binding.json", binding)
        tables = stage / "tables"
        report = analyze_study(study, tables, make_figures=False)
        if report.source_plan != plan.plan_fingerprint:
            raise ValueError("the source plan changed during export; retry with a stable design")
        if require_complete and not report.complete:
            raise ValueError(f"recommendation study is incomplete: {report.completed}/{report.planned}")
        manifest = BundleManifest(schema=SCHEMA, exported_at_utc=datetime.now(timezone.utc).isoformat(),
            source_dataset=portable_path(dataset_raw_root(dataset, plan), base=output / "data"),
            observation_dataset=portable_path(dataset, base=output / "data"),
            plan_fingerprint=plan.plan_fingerprint, profile=plan.profile,
            available_records=report.available_records, completed=report.completed, planned=report.planned,
            files={path.relative_to(stage).as_posix(): sha(path) for path in sorted(stage.rglob("*")) if path.is_file()})
        atomic_json(stage / "manifest.json", manifest)
        backup = output / ".previous-data"
        current = output / "data"
        if current.exists():
            current.rename(backup)
        try:
            stage.rename(current)
        except BaseException:
            if backup.exists():
                backup.rename(current)
            raise
        shutil.rmtree(backup, ignore_errors=True)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return manifest


def read_bundle_manifest(bundle):
    bundle = Path(bundle).resolve()
    with session_lock(bundle / "runtime"):
        _recover_data(bundle)
        manifest = parse_dataclass(BundleManifest, json.loads((bundle / "data/manifest.json").read_text()))
        if manifest.schema != SCHEMA:
            raise ValueError("unsupported manuscript data schema")
        for relative, expected in manifest.files.items():
            path = bundle / "data" / relative
            if not path.resolve().is_relative_to((bundle / "data").resolve()) or sha(path) != expected:
                raise ValueError(f"portable data changed: {relative}")
        return manifest
