"""Exercise the entire grid-audit workflow with a deterministic solver substitute."""

import shutil
import sqlite3
from contextlib import closing

import pytest

from common.io.json import read_json, sha
from common.io.tables import csv_rows
from common.runtime.failures import ProtocolError
from experiments.paper_theory.evidence import grid_audit as cli
from experiments.paper_theory.evidence import grid_audit_run as run
from experiments.paper_theory.evidence.main_design import StudyDesign, formal_settings


def test_formal_grid_uses_the_matched_method_and_the_numerical_controls():
    plan = cli.design()
    settings = formal_settings()
    base = StudyDesign(settings).topic_base("matched")
    assert plan["bins"] == [81, 161, 241, 321]
    assert plan["reference_bins"] == settings.numerical_reference_bins == 241
    assert len(plan["tasks"]) == 192 + 48
    for epsilon in plan["epsilons"]:
        for initial in range(4):
            group = [t for t in plan["tasks"] if t["parameters"]["epsilon"] == epsilon and t["initial"] == initial]
            assert {t["initial_seed"] for t in group} == {17000 + initial}
            assert {t["parameters"]["ratio"] for t in group} == {10}
            assert {t["parameters"]["opinion_tolerance"] for t in group} == {epsilon}
            assert {t["parameters"]["opinion_method"] for t in group} == {base.opinion_method} == {"measure_moving"}
            assert len([t for t in group if t["kind"] == "micro_only"]) == 16
            assert {t["parameters"]["bins"] for t in group if t["kind"] == "pair_only"} == set(plan["bins"])


def _simulate(task, binary, directory):
    bins = task["parameters"]["bins"]
    frames = [{"step": s, "time": float(s)} for s in (0, 1, 5, 10)]
    micro = task["kind"] == "micro_only"
    prefix = "exact_" if micro else ""
    for frame in frames:
        frame[prefix + "node_energy"] = 1 - frame["step"] / (12 if micro else 15)
        frame[prefix + "edge_energy"] = 1 - frame["step"] / (13 if micro else 17)
    frames[-1]["rho" if micro else "projected_rho"] = [1.0] + [0.0] * (bins - 1)
    return {"initial_hash": "shared", **({"frames": frames} if micro else {"pair": {"frames": frames}})}


def test_cli_seals_and_replays_sqlite_without_regenerating_or_reading_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(
        run, "build", lambda *a: {"binary": "test", "binary_sha256": "binary", "source_fingerprint": "code"}
    )
    monkeypatch.setattr(run, "population_request", lambda task, *, inspection: {"id": task["id"], "request": {}})
    monkeypatch.setattr(run, "_simulate", _simulate)
    monkeypatch.setitem(run.PROTOCOL, "bootstrap_samples", 10)
    args = ["--directory", str(tmp_path)]
    frozen = cli.main(["plan", "--smoke", *args])
    root = cli.main(["run", "--smoke", *args])
    assert frozen == run.read_plan(tmp_path)
    db = root / cli.ANALYSIS
    manifest = read_json(root / "manifest.json")
    assert manifest["rows"] == {cli.TABLE: 4, "comparison_fields": 324, "grid_summary": 1}
    assert manifest["raw_sha256"] == sha(tmp_path / run.DATABASE)
    assert manifest["files"][db.name] == sha(db)
    assert len(list(csv_rows(root / "grid_summary.csv"))) == 1
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert conn.execute("SELECT count(*) FROM conditional_ensemble_grid WHERE d_edge>0").fetchone() == (4,)
    for name in ("grid_audit.png", "grid_audit.pdf", "grid_audit.tex", "grid_energy.tex", "grid_relaxation.tex"):
        assert (tmp_path / "figures" / name).stat().st_size > 0

    def forbidden(*args, **kwargs):
        raise AssertionError("offline stage tried to generate or run a design")

    for module in (run, cli):
        for key in ("design", "freeze", "execute"):
            monkeypatch.setattr(module, key, forbidden)
    monkeypatch.setattr(run, "build", forbidden)
    monkeypatch.setattr(run, "population_request", forbidden)
    assert cli.main(["analyze", *args]) == root
    assert sha(db) == manifest["files"][db.name]
    (root / (cli.TABLE + ".csv")).write_text("invalid CSV")
    target = cli.main(["plot", *args, "--output-dir", str(tmp_path / "redraw")])
    assert sha(target / "grid_audit.png") == sha(tmp_path / "figures/grid_audit.png")
    portable = tmp_path / "tables"
    portable.mkdir()
    for file in (db, root / "manifest.json"):
        shutil.copyfile(file, portable / file.name)
    monkeypatch.chdir(portable)
    target = cli.main(["plot", "--directory", ".", "--tables-only", "--output-dir", "../relocated"])
    assert sha(target / "grid_audit.png") == sha(tmp_path / "figures/grid_audit.png")
    assert not read_json(target / "manifest.json")["verified_raw"]
    assert not list(tmp_path.rglob("*.sqlite-*"))
    with pytest.raises(ValueError, match="overlap"):
        cli.plot(tmp_path, root)
    db.write_bytes(db.read_bytes() + b"changed")
    with pytest.raises(ProtocolError, match="analysis differs"):
        cli.main(["plot", *args])


def test_rejects_unbound_plan_without_writing_to_the_original_directory(tmp_path):
    saved = tmp_path / "plan.json"
    saved.write_text('{"schema": 1, "tasks": []}')
    original = saved.read_bytes()
    with pytest.raises(ProtocolError, match="plan"):
        cli.main(["analyze", "--directory", str(tmp_path)])
    assert list(tmp_path.iterdir()) == [saved]
    assert saved.read_bytes() == original
