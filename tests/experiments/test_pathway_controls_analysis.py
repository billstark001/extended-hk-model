"""Typed offline controls disclose conventions and resume verified arm results."""
import numpy as np
import pandas as pd
import pytest
import os
import shutil
from dataclasses import replace
from common.io.json import atomic_json, fingerprint
from common.storage.documents import DocumentStore
from experiments.paper.mechanisms.pathway_formation import __main__ as cli, study
from experiments.paper.mechanisms.pathway_formation.design import make_plan, arm_metadata
from experiments.paper.mechanisms.pathway_formation.contracts import (ArmIdentity, ArmMeasurement, IntegralRow,
    SnapshotIndex, SnapshotEntry, SnapshotInput, arm_identity_key)
from ehk.analysis.models import AnalysisProtocol
from ehk.analysis.statistics import source_identity


@pytest.mark.parametrize("endpoint_complement,expected", [(True,.325),(False,.075)])
def test_control_analysis_records_the_selected_endpoint_policy_and_resumes(tmp_path, monkeypatch, endpoint_complement, expected):
    import smp_bindings
    from ehk.micro import observables
    plan = replace(make_plan(cases=["baseline"], replicates=1, horizon=8, node_count=8, follow_count=2), plan_fingerprint="plan")
    metadata = arm_metadata(plan.tasks[0], "full")
    raw = tmp_path / "raw" / metadata.UniqueName
    raw.mkdir(parents=True)
    atomic_json(raw / "metadata.json", metadata)
    monkeypatch.setattr(study, "export_snapshots", lambda path: SnapshotIndex(1,"plan",()))
    monkeypatch.setattr(study, "read_plan", lambda path: plan)
    monkeypatch.setattr(study, "ARMS", ["full"])
    calls = []
    class Record:
        max_step = 8
        is_finished = is_sanitized = True
        def __init__(self,*args):
            pass
        def __enter__(self):
            calls.append("compute")
            return self
        def __exit__(self,*args):
            pass
    monkeypatch.setattr(smp_bindings,"RawSimulationRecord",Record)
    monkeypatch.setattr(observables,"get_indices",lambda record: (
        np.array([0,8]),np.array([.25,.5]),np.array([.3,.5]),np.array([.4,.6])))
    first = study.analyze(tmp_path, endpoint_complement=endpoint_complement)
    assert first.arms == 1
    study.analyze(tmp_path, endpoint_complement=endpoint_complement)
    assert calls == ["compute"]
    moved = tmp_path.with_name(tmp_path.name + "-moved")
    shutil.copytree(tmp_path, moved, copy_function=shutil.copy)
    study.analyze(moved, endpoint_complement=endpoint_complement)
    assert calls == ["compute"]
    (raw / "additional-channel.dat").write_bytes(b"source changed")
    study.analyze(tmp_path, endpoint_complement=endpoint_complement)
    assert calls == ["compute","compute"]
    saved = pd.read_csv(tmp_path / "analysis/pathway_integrals.csv").iloc[0]
    assert saved["I_w"] == pytest.approx(expected)
    assert bool(saved["endpoint_complement"]) == endpoint_complement
    with DocumentStore(tmp_path / "analysis/analysis.sqlite",readonly=True) as store:
        receipt = next(store.values("controls.receipts"))
    assert receipt["endpoint_complement"] == endpoint_complement
    assert receipt["metric_protocol"]["endpoint_complement"] == endpoint_complement


def test_arm_measurement_storage_authenticates_portable_content_and_preserves_protocol(tmp_path):
    dataset = tmp_path / "first"
    raw = dataset / "raw/one"
    raw.mkdir(parents=True)
    payload = raw / "events.bin"
    payload.write_bytes(b"observed")
    protocol = AnalysisProtocol(common_statistics=("saved historical metric",), versions={"producer": "original"})
    identity = ArmIdentity("frozen-plan", "pair", "full", source_identity(raw), protocol)
    measurement = ArmMeasurement(identity, (), IntegralRow("pair", "baseline", 0, "full", 8, .25, True))
    key = arm_identity_key(identity)
    with DocumentStore(dataset / "analysis/analysis.sqlite") as store:
        assert study.put_arm_measurement(store, measurement) == key
        saved = store.get("controls.arm_metrics", key)
        assert saved["identity"]["source"]["directory"] == "../raw/one"
        assert fingerprint(saved["identity"]["analysis"]) == fingerprint(protocol)

    moved = tmp_path / "different location"
    shutil.copytree(dataset, moved, copy_function=shutil.copy)
    target = moved / "raw/one/events.bin"
    timestamp = target.stat()
    os.utime(target, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns + 5_000_000_000))
    current = replace(identity, source=source_identity(target.parent))
    assert arm_identity_key(current) == key
    assert arm_identity_key(replace(current, analysis=replace(protocol, endpoint_complement=False))) != key
    with DocumentStore(moved / "analysis/analysis.sqlite", readonly=True) as store:
        restored = study.get_arm_measurement(store, key)
        assert restored.identity.source.directory == str(target.parent.resolve())
        assert arm_identity_key(restored.identity) == key
        assert restored.integral == measurement.integral
        assert fingerprint(restored.identity.analysis) == fingerprint(protocol)
        timestamp = target.stat()
        target.write_bytes(b"tampered")
        os.utime(target, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns))
        with pytest.raises(ValueError, match="SHA256"):
            study.get_arm_measurement(store, key)


@pytest.mark.parametrize("flag,expected", [([],True),(["--no-endpoint-complement"],False)])
def test_control_cli_defaults_to_complement_and_can_disable_it(tmp_path,monkeypatch,flag,expected):
    calls=[]
    monkeypatch.setattr(cli,"analyze",lambda *args,**kwargs:calls.append((args,kwargs)))
    cli.main(["analyze","--directory",str(tmp_path),*flag])
    assert calls==[((tmp_path,),{"endpoint_complement":expected,"concurrency":4,"force":False})]


def test_snapshot_plot_reads_analyzed_sqlite_with_raw_checkpoints_disconnected(tmp_path,monkeypatch):
    plan=replace(make_plan(cases=["baseline"],replicates=1,horizon=8,node_count=8,follow_count=2),plan_fingerprint="frozen")
    monkeypatch.setattr(study,"read_plan",lambda path:plan)
    monkeypatch.setattr(study,"ARMS",["full"])
    monkeypatch.setattr(study,"export_snapshots",lambda *args:pytest.fail("plot started raw analysis"))
    monkeypatch.setattr(study,"_physical",lambda *args:pytest.fail("plot opened raw checkpoint"))
    with DocumentStore(tmp_path / "analysis.sqlite") as store:
        store.put("controls.index","frozen",SnapshotIndex(1,"frozen",(
            SnapshotEntry("pair","baseline",0,"full",0,"unused","source-sha","state","state-fp"),)))
        store.put("controls.snapshots","state",SnapshotInput(1,0,"HK",(0,1),(-.3,.3),((0,1),),()))
    assert (study.plot_snapshots(tmp_path) / "pair.png").stat().st_size >100
