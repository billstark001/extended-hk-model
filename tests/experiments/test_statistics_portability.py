"""Moving authenticated observations does not create another scientific run."""

import json
import os
import shutil
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from common.io.json import fingerprint
from common.storage.sqlite_lifecycle import seal_connection
from ehk.analysis.records import StatisticsStore
from ehk.analysis.statistics import analyze_statistics, authenticate_source_identity, source_identity
from ehk.micro.scenarios import create_scenario_metadata
from tests.experiments.test_paper_adapters import fake_statistics


def test_statistics_resume_after_copy_without_preserving_timestamps(tmp_path, monkeypatch):
    first = tmp_path / "first"
    raw = first / "raw/existing"
    raw.mkdir(parents=True)
    (raw / "trajectory.json").write_text('{"channels":1}')
    (raw / "payload.bin").write_bytes(b"unique raw physical state")
    metadata = create_scenario_metadata("existing")
    database = first / "statistics/stats.sqlite"
    original = analyze_statistics(fake_statistics, first / "raw", database, "fixed-origin", [metadata], mode="fixture")
    second = tmp_path / "different name"
    shutil.copytree(first, second, copy_function=shutil.copy)
    monkeypatch.chdir(tmp_path)
    copied = analyze_statistics(fake_statistics, second / "raw", second / "statistics/stats.sqlite",
                                "fixed-origin", [metadata], mode="fixture")
    assert copied.analysis_id == original.analysis_id
    assert copied.records[0].state == "cached"
    with StatisticsStore(second / "statistics/stats.sqlite", readonly=True) as store:
        record = store.records()[0]
    assert not Path(record.source.directory).is_absolute()
    assert source_identity(raw).fingerprint == source_identity(second / "raw/existing").fingerprint


def test_bulk_bytes_are_authenticated_even_if_size_and_mtime_are_unchanged(tmp_path):
    path = tmp_path / "payload.bin"
    path.write_bytes(b"original")
    previous = source_identity(tmp_path)
    timestamp = path.stat()
    path.write_bytes(b"modified")
    os.utime(path, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns))
    current = source_identity(tmp_path)
    assert current.fingerprint != previous.fingerprint


def test_sealed_sqlite_source_authenticates_after_copy(tmp_path):
    raw = tmp_path / "first/raw"
    raw.mkdir(parents=True)
    database = raw / "events.db"
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE events(value TEXT)")
        connection.executemany("INSERT INTO events VALUES (?)", [("first",), ("second",)])
        connection.commit()
        seal_connection(connection)
    original = source_identity(raw)
    assert {item.path for item in original.files} == {"events.db"}

    moved = tmp_path / "another location/raw"
    shutil.copytree(raw, moved, copy_function=shutil.copy)
    with closing(sqlite3.connect((moved / "events.db").as_uri() + "?immutable=1", uri=True)) as check:
        assert check.execute("SELECT value FROM events ORDER BY rowid").fetchall() == [("first",), ("second",)]
    assert authenticate_source_identity(original, moved).fingerprint == original.fingerprint


def test_checkpointed_sqlite_requires_current_content_descriptors(tmp_path):
    database = tmp_path / "events.db"
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA wal_autocheckpoint=0")
        connection.execute("CREATE TABLE events(value TEXT)")
        connection.execute("INSERT INTO events VALUES ('committed')")
        connection.commit()
        original = source_identity(tmp_path)
        assert {item.path for item in original.files} == {"events.db", "events.db-wal"}

        seal_connection(connection)

        with pytest.raises(ValueError, match="size|SHA256"):
            authenticate_source_identity(original, tmp_path)
        current = source_identity(tmp_path)
        assert {item.path for item in current.files} == {"events.db", "events.db-wal"}
        assert current.fingerprint != original.fingerprint
        assert authenticate_source_identity(current, tmp_path).fingerprint == current.fingerprint


def test_appledouble_tree_is_excluded_from_source_identity(tmp_path):
    (tmp_path / "payload").write_bytes(b"observations")
    original = source_identity(tmp_path)
    (tmp_path / "__MACOSX/nested").mkdir(parents=True)
    (tmp_path / "__MACOSX/nested/unprefixed").write_bytes(b"metadata")
    (tmp_path / "._directory").mkdir()
    (tmp_path / "._directory/payload").write_bytes(b"metadata")
    (tmp_path / "._payload").write_bytes(b"metadata")
    assert source_identity(tmp_path).fingerprint == original.fingerprint


def test_legacy_timestamp_change_needs_an_authenticated_content_crosswalk(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    payload = raw / "payload.bin"
    payload.write_bytes(b"same raw observation")
    modern = source_identity(raw)
    legacy_files = tuple(replace(item, sha256=None) for item in modern.files)
    legacy = replace(modern, files=legacy_files, fingerprint=fingerprint(legacy_files),
                     identity_method="legacy size+mtime_ns")
    stat = payload.stat()
    os.utime(payload, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    with pytest.raises(ValueError, match="timestamp"):
        authenticate_source_identity(legacy, raw)
    receipt = tmp_path / "copy-receipt.json"
    receipt.write_text(json.dumps({"schema": "ehk-content-crosswalk/v1", "identities": {
        legacy.fingerprint: {"legacy_descriptor_sha256": fingerprint(legacy.files),
                             "files": {item.path: {"size": item.size, "sha256": item.sha256}
                                       for item in modern.files}}
    }}))
    monkeypatch.setenv("EHK_CONTENT_RECEIPT", str(receipt))
    assert authenticate_source_identity(legacy, raw).fingerprint == modern.fingerprint
    payload.write_bytes(b"tampered observation")
    with pytest.raises(ValueError, match="SHA256"):
        authenticate_source_identity(legacy, raw)
