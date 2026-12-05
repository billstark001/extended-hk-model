"""Audit exports retain content identities and usable owner-relative provenance."""

import csv
import hashlib
import itertools
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
import pytest

from common.io.json import atomic_json, sha
from common.io.references import ResourceRef, resolve_path
from common.storage.documents import DocumentStore
from common.storage.tables import RowTables
from ehk.analysis.models import AnalysisProtocol
from ehk.analysis.records import ScenarioStatistics, StatisticsStore
from ehk.analysis.trajectories import piecewise_linear_integral_trapz
from ehk.metrics.protocol import METRIC_REVISION, metric_protocol
from ehk.metrics.trajectory import pathway_index
from ehk.micro.scenarios import create_scenario_metadata
from experiments.paper.validation.pathway_metrics import collection, recovered_pilot, smoke
from experiments.paper.validation.pathway_metrics import legacy_stats_audit as legacy
from experiments.paper.validation.simulator_audit.figures import anomaly
from experiments.paper.validation.simulator_audit.figures.__main__ import _export


def _save(path, namespace, documents):
    with DocumentStore(path) as store:
        for index, document in enumerate(documents):
            store.put(namespace, str(index), document)
        store.seal()


def _audit_rows():
    old, new = [], []
    for index, (origin, policy, repost, high) in enumerate(itertools.product(
        legacy.ORIGINS, ("OpinionM9", "StructureM9"), (0., .5), (False, True)
    )):
        p, h = np.array([0., .8]), np.full(2, .8 if high else .2)
        row = dict(name=f"run-{index}", origin=origin, policy=policy, p=repost, kh=0,
            tolerance=.45, decay=.01, rewiring=.1, step=10, active_step=8,
            x_indices=np.array([0, 10]), p_index=p, h_index=h, g_index=np.array([.2, .4]),
            Iw=pathway_index(p, h), triads=12 if policy == "OpinionM9" else 10,
            event_count=10, event_step_mean=4., last_opinion_peak_count=1)
        old.append(row)
        new.append(dict(row, origin=legacy.ORIGINS[origin]))
    return old, new


def test_audit_reanalysis_after_independent_rename_binds_content_not_input_mount(tmp_path, monkeypatch):
    monkeypatch.delenv("EHK_CATALOG", raising=False)
    monkeypatch.delenv("EHK_PATH_MAP", raising=False)
    original = tmp_path / "original"
    archived, primary = original / "archive.sqlite", original / "current.sqlite"
    _save(archived, "fixture", [{"archived": True}])
    _save(primary, "fixture", [{"archived": False}])
    old, new = _audit_rows()
    # The production readers deliberately require the full historical cohorts;
    # keep their scalar audit inputs small while exercising the real analysis/store.
    monkeypatch.setattr(legacy, "read_legacy", lambda path: old)
    monkeypatch.setattr(legacy, "read_primary", lambda paths: new)
    monkeypatch.setattr(legacy, "historical_auc", lambda: (piecewise_linear_integral_trapz, "0" * 64))
    monkeypatch.setattr(legacy, "git", lambda *args: b"historical-fixture")
    first = legacy.analyze(archived, [primary], original / "report")
    moved = tmp_path / "moved"
    shutil.copytree(original, moved)
    (moved / "inputs").mkdir()
    moved_archive, moved_primary = moved / "inputs/old.sqlite", moved / "inputs/new.sqlite"
    (moved / "archive.sqlite").rename(moved_archive)
    (moved / "current.sqlite").rename(moved_primary)
    monkeypatch.chdir(tmp_path)
    output = moved / "reanalyzed"
    again = legacy.analyze(moved_archive, [moved_primary], output)
    assert first["report_id"] == again["report_id"]
    assert first["legacy_database"] != again["legacy_database"]
    assert resolve_path(again["legacy_database"], base=output) == moved_archive
    assert resolve_path(again["primary_databases"][0], base=output) == moved_primary
    assert all(sha(resolve_path(locator, base=output)) == digest
        for locator, digest in again["input_sha256"].items())
    with DocumentStore(output / "analysis.sqlite", readonly=True) as store:
        assert store.get(legacy.REPORTS, again["report_id"]) == again
        assert store.get(legacy.TABLES, again["tables"]["grouped_summary"])
    monkeypatch.setattr(legacy, "plot_exhibits", lambda *args: None)
    exported = moved / "exports/review"
    legacy.export(output / "analysis.sqlite", again["report_id"], exported)
    receipt = json.loads((exported / "provenance.json").read_text())
    assert legacy.report_identity(receipt) == again["report_id"]
    assert resolve_path(receipt["legacy_database"], base=exported) == moved_archive
    assert resolve_path(receipt["primary_databases"][0], base=exported) == moved_primary
    assert all(sha(resolve_path(locator, base=exported)) == digest
        for locator, digest in receipt["input_sha256"].items())
    # Distinct content at the same pathname cannot reuse the original report id.
    with DocumentStore(moved_primary) as store:
        store.put("fixture", "changed", {"changed": True})
        store.seal()
    assert legacy.analyze(moved_archive, [moved_primary], moved / "changed")["report_id"] != first["report_id"]


def test_historical_audit_receipt_exports_without_rewriting_its_identity(tmp_path, monkeypatch):
    receipt = dict(schema=2, legacy_database="Z:/historical/archive.sqlite",
        primary_databases=["Z:/historical/current.sqlite"], input_sha256={"Z:/historical/archive.sqlite": "0" * 64})
    report_id = hashlib.sha256(legacy.canonical(receipt).encode()).hexdigest()
    receipt.update(report_id=report_id, tables={"saved": report_id + "/saved"})
    database = tmp_path / "historical.sqlite"
    with DocumentStore(database) as store:
        store.put(legacy.REPORTS, report_id, receipt)
        store.put(legacy.TABLES, receipt["tables"]["saved"], [{"value": 2}])
        store.seal()
    frozen = sha(database)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(legacy, "plot_exhibits", lambda *args: None)
    legacy.export(database, report_id, tmp_path / "export")
    assert json.loads((tmp_path / "export/provenance.json").read_text()) == receipt
    assert legacy.report_identity(receipt) == report_id
    assert sha(database) == frozen


def test_recovered_pilot_exports_relative_inputs_after_copy_and_cwd_change(tmp_path, monkeypatch):
    monkeypatch.delenv("EHK_CATALOG", raising=False)
    original = tmp_path / "original"
    pilot, current, diagnostics = original / "pilot.sqlite", original / "current.sqlite", original / "diagnostics.csv"
    names = ["s_grad_sim0_rw0_dc3_rt1_st", "s_grad_sim0_rw3_dc3_rt1_st", *[f"run-{i}" for i in range(30)]]
    rows = [dict(name=name, origin="F-data2-metric-pilot-20261127", analysis_id=recovered_pilot.PILOT_ANALYSIS,
        metric_revision=5, complete=True, stale=False, endpoint_complement=True, pathway_integral=.5,
        source={"fingerprint": "recorded-raw"}, metadata={"Nodes": 24}, post_retain_count=0 if i < 24 else 2,
        separation_step=16, segregation_step=32, pathway_label="PbS") for i, name in enumerate(names)]
    _save(pilot, recovered_pilot.NAMESPACE, rows)
    _save(current, recovered_pilot.NAMESPACE, [dict(row, origin="original-data2", metric_revision=6,
        analysis_id=recovered_pilot.PRIMARY_ANALYSIS) for row in rows])
    recovered_pilot.write_csv(diagnostics, [dict(name=name, separation_step=16, segregation_step=32,
        first_passage="PbS", I_w=.5) for name in names])
    moved = tmp_path / "moved"
    shutil.copytree(original, moved)
    monkeypatch.chdir(tmp_path)
    output = moved / "review"
    monkeypatch.setattr(sys, "argv", ["recovered-pilot", "--pilot-database", str(moved / pilot.name),
        "--database", str(moved / current.name), "--diagnostics", str(moved / diagnostics.name), "--output", str(output)])
    recovered_pilot.main()
    with (output / "recovered_pilot_provenance.csv").open(encoding="utf-8", newline="") as stream:
        receipt = {row["property"]: row["value"] for row in csv.DictReader(stream)}
    assert resolve_path(receipt["pilot_database"], base=output) == moved / pilot.name
    assert resolve_path(json.loads(receipt["current_databases"])[0], base=output) == moved / current.name
    assert receipt["pilot_database"] == "../pilot.sqlite"


def test_archived_anomaly_rows_keep_output_anchor_through_sqlite_and_csv(tmp_path, monkeypatch):
    monkeypatch.delenv("EHK_CATALOG", raising=False)
    original, output = tmp_path / "original", tmp_path / "original/review"
    database = original / "statistics.sqlite"
    _save(database, "ehk-paper-statistics-v3", [dict(origin="batch", name="one", decay=.01, rewiring=.1,
        repost_rate=.5, post_retain_count=6, complete=True, stale=False, recsys_type="OpinionM9",
        analysis_id="analysis", last_opinion_peak_count=3, p_index=np.array([.2, .8]),
        pathway_integral=.5, step=16, g_index_mean_active=.4, endpoint_complement=True)])
    output.mkdir()
    _export(output, {"archived_cell": anomaly._archived([database], base=output)})
    moved = tmp_path / "moved"
    shutil.copytree(original, moved)
    monkeypatch.chdir(tmp_path)
    with RowTables(moved / "review/summary.sqlite", readonly=True) as store:
        row = next(store.rows("archived_cell"))
    with (moved / "review/archived_cell.csv").open(encoding="utf-8", newline="") as stream:
        csv_row = next(csv.DictReader(stream))
    assert row["source_database"] == csv_row["source_database"] == "../statistics.sqlite"
    assert resolve_path(row["source_database"], base=moved / "review") == moved / database.name


@pytest.mark.parametrize("typed", [False, True])
def test_smoke_resolves_primary_receipt_and_persists_relative_report(tmp_path, monkeypatch, typed):
    monkeypatch.delenv("EHK_CATALOG", raising=False)
    main_scan = tmp_path / "main-scan"
    database = main_scan / "statistics/stats-v3.sqlite"
    database.parent.mkdir(parents=True)
    database.write_bytes(b"saved statistics")
    reference = asdict(ResourceRef(scope="manifest", path="statistics/stats-v3.sqlite", sha256=sha(database))) if typed else "statistics/stats-v3.sqlite"
    atomic_json(main_scan / "verification.json", dict(state="complete", origin="batch", analysis_id="analysis", primary_database=reference))
    moved = tmp_path / "moved-main-scan"
    shutil.copytree(main_scan, moved)
    monkeypatch.chdir(tmp_path)
    received = []
    monkeypatch.setattr(smoke.study, "prepare", lambda study, databases, *args, **kwargs: received.extend(databases))
    monkeypatch.setattr(smoke.study, "collect", lambda *args, **kwargs: dict(state="complete", observations=42))
    monkeypatch.setattr(smoke.report, "analyze", lambda study, output: dict(report_id="saved",
        analysis_database=str(output / "analysis.sqlite"), output=str(output)))
    output = tmp_path / "pathway-smoke"
    smoke.run(moved, output, tmp_path / "unused-probe")
    assert received == [moved / "statistics/stats-v3.sqlite"]
    receipt = json.loads((output / "verification.json").read_text())
    assert receipt["report"]["analysis_database"] == "report/analysis.sqlite"
    assert receipt["report"]["output"] == "report"


def test_collector_reanchors_nested_source_and_reuses_copied_result(tmp_path, monkeypatch):
    monkeypatch.delenv("EHK_CATALOG", raising=False)
    monkeypatch.delenv("EHK_PATH_MAP", raising=False)
    original = tmp_path / "original"
    raw = original / "raw/one"
    raw.mkdir(parents=True)
    (raw / "events.db").write_bytes(b"frozen raw input; this boundary test does not measure")
    source = collection.source_identity(raw)
    with StatisticsStore(original / "primary.sqlite") as store:
        store.put(ScenarioStatistics(name="one", origin="batch", complete=True, step=16,
            metric_revision=METRIC_REVISION, endpoint_complement=True, pathway_integral=.5,
            metadata=create_scenario_metadata("one"), source=source,
            p_index=np.array([.2, .8]), g_index=np.array([.3, .9]), h_index=np.array([.1, .7])),
            analysis_id="analysis", mode="gradation", protocol=AnalysisProtocol(
                metrics=metric_protocol(endpoint_complement=True), endpoint_complement=True))
        store.documents.seal()
    (original / "probe.exe").write_bytes(b"frozen probe; never executed")
    atomic_json(original / "selection.json", dict(schema=1, tasks=[dict(origin="batch", name="one")]))
    monkeypatch.setattr(collection, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(collection, "measure", lambda ref, protocol, identity, **kwargs:
        collection.ComparisonResult(2, "complete", identity, ref, (), None, None, None, 0.))

    def run(root):
        return collection.analyze(["primary.sqlite"], "analysis", "selection.json",
            "results/comparison.sqlite", "probe.exe", concurrency=1, base=root)

    assert run(original)["completed"] == 1
    database = original / "results/comparison.sqlite"
    with DocumentStore(database, readonly=True) as store:
        document = next(store.values(collection.NAMESPACE))
        frozen = store.connection.execute("SELECT key,body,updated_ns FROM documents WHERE namespace=?",
            (collection.NAMESPACE,)).fetchall()
    primary = document["primary"]
    assert primary["source_identity"]["directory"] == primary["raw_directory"] == "../raw/one"
    assert collection.primary_digest(primary) == collection.primary_digest(dict(primary,
        source_identity=dict(primary["source_identity"], directory="another/location")))
    moved = tmp_path / "moved"
    shutil.copytree(original, moved)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(collection, "measure", lambda *args, **kwargs: pytest.fail("cached input remeasured"))
    assert run(moved)["cached"] == 1
    with DocumentStore(moved / "results/comparison.sqlite", readonly=True) as store:
        assert store.connection.execute("SELECT key,body,updated_ns FROM documents WHERE namespace=?",
            (collection.NAMESPACE,)).fetchall() == frozen
    assert resolve_path(primary["source_identity"]["directory"], base=moved / "results") == moved / "raw/one"
