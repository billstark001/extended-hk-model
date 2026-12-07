"""Relocation and read-only contracts of the migrated activity workflows."""

import csv
import hashlib
import json
import shutil
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path

import lz4.frame
import numpy as np
import pytest

from common.io.references import resolve_path
from experiments.paper.main_scan.activity_residuals import historical, plot
from experiments.paper.main_scan.initial_activity import analytic, run


def test_formal_data1_hash_guard_remains_active_with_python_optimization(tmp_path):
    database = tmp_path / "not-the-formal-database.sqlite"
    database.write_bytes(b"unrelated input")
    output = tmp_path / "output"
    result = subprocess.run(
        [
            sys.executable,
            "-O",
            "-B",
            "-m",
            "experiments.paper.main_scan.activity_residuals.analyze",
            "--database",
            str(database),
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "source differs from the formal data1 receipt" in result.stderr
    assert database.read_bytes() == b"unrelated input"
    assert not output.exists()


def test_historical_prefix_reads_count_channels_without_source_writes(tmp_path):
    path = tmp_path / "accumulated-state.lz4"
    opinions = np.array([[-0.5, 0.5], [-0.4, 0.45], [-0.3, 0.4]], dtype="<f4")
    counts = np.arange(24, dtype="<i2").reshape(3, 2, 4)
    path.write_bytes(lz4.frame.compress(struct.pack("<ii", 3, 2) + opinions.tobytes() + counts.tobytes()))
    before = path.read_bytes(), path.stat().st_mtime_ns
    observed, channels, receipt = historical._prefix(path, first_counts=True)
    np.testing.assert_array_equal(observed, opinions[:2])
    np.testing.assert_array_equal(channels, counts[:2])
    assert receipt["steps"] == 2 and receipt["agents"] == 2
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert list(tmp_path.iterdir()) == [path]
    path.write_bytes(lz4.frame.compress(struct.pack("<ii", 3, 2) + opinions[0].tobytes()))
    with pytest.raises(ValueError, match="truncated"):
        historical._prefix(path, first_counts=True)


def test_historical_sqlite_rejects_wal_and_cannot_write(tmp_path):
    database = tmp_path / "events.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE events(step INTEGER)")
    before = database.read_bytes()
    connection = historical.immutable_database(database)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("INSERT INTO events VALUES (1)")
    finally:
        connection.close()
    assert database.read_bytes() == before
    assert not database.with_name("events.db-shm").exists()
    wal = database.with_name("events.db-wal")
    wal.write_bytes(b"uncheckpointed")
    with pytest.raises(ValueError, match="nonempty WAL"):
        historical.immutable_database(database)
    assert wal.read_bytes() == b"uncheckpointed"


def test_residual_renderer_uses_relocated_authenticated_tables(tmp_path, monkeypatch):
    original = tmp_path / "original"
    original.mkdir()
    contrast = dict(
        scope="kh0_p0",
        definition="mean_iw_0.6",
        alpha=0.05,
        residual_dex=-0.2,
        residual_ci_conditional_low=-0.3,
        residual_ci_conditional_high=-0.1,
        joint_estimable_fraction=1,
    )
    matched = dict(
        scope="kh0_p0",
        definition="mean_iw_0.6",
        alpha_structure=0.05,
        log_q_residual=-0.14,
        log_q_residual_ci_conditional_low=-0.22,
        log_q_residual_ci_conditional_high=-0.06,
        joint_estimable_fraction=1,
    )
    outputs = {}
    for role, row in (("contrasts", contrast), ("matched_activity", matched)):
        path = original / (role + ".csv")
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        outputs[role] = dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    source = original / "data1_analysis_manifest.json"
    source.write_text(
        json.dumps(
            dict(
                schema="ehk-data1-main-scan-residual-v2",
                path_base="manifest-directory",
                outputs=outputs,
                bootstrap=dict(replicates=100),
                initial_prediction_dex=-0.3627,
                matched_initial_activity=dict(alpha_factor=2.2762, q_factor=0.9875),
            )
        )
    )
    copied = tmp_path / "copied"
    shutil.copytree(original, copied)
    shutil.rmtree(original)
    neutral = tmp_path / "different-cwd"
    neutral.mkdir()
    monkeypatch.chdir(neutral)
    output = tmp_path / "figures"
    source = copied / source.name
    monkeypatch.setattr(sys, "argv", ["plot", "--source", str(source), "--output", str(output)])
    plot.main()
    manifest = json.loads((output / "figure_manifest.json").read_text())
    assert manifest["path_base"] == "manifest-directory"
    assert resolve_path(manifest["source"]["path"], base=output) == source
    assert len(manifest["outputs"]) == 6
    for name, info in manifest["outputs"].items():
        assert not Path(name).is_absolute()
        resolve_path(name, base=output, expected_sha256=info["sha256"])
    (copied / "contrasts.csv").write_text("tampered")
    monkeypatch.setattr(sys, "argv", ["plot", "--source", str(source), "--output", str(tmp_path / "bad")])
    with pytest.raises(ValueError, match="SHA256"):
        plot.main()
    assert not (tmp_path / "bad").exists()


def test_sweep_retains_native_slot_rounding_and_rate_independent_coefficients():
    # The k_R=4 case has zero exploration slots; Python bankers' rounding or
    # a nominal fractional budget would change the historical exposure design.
    assert analytic.m9_slot_counts(4) == (4, 0)
    assert analytic.m9_slot_counts(5) == (4, 1)
    cells = run.design()
    assert len(cells) == 48 and len({run.key(row) for row in cells}) == 47
    p = analytic.Parameters(epsilon=0.45, k_n=15, k_r=10, alpha=0.1, q=0.2)
    for policy in run.POLICIES:
        coefficients = analytic.global_estimates(policy, p, intervals=100)
        assert coefficients["R"] == pytest.approx(0.2 * coefficients["h"])
        assert coefficients["V"] == pytest.approx(0.1 * coefficients["m"])
