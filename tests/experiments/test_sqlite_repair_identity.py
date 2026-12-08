"""Container repairs preserve observations without weakening other identities."""
import json
import os
import shutil
import sqlite3
from dataclasses import replace

import pytest

from common.io.json import fingerprint, sha
from ehk.analysis.statistics import analysis_protocol, authenticate_source_identity, source_identity


def descriptor(path):
    info = path.stat()
    return dict(size=info.st_size, mtime_ns=info.st_mtime_ns, sha256=sha(path))


@pytest.fixture
def repaired(tmp_path):
    raw = tmp_path / "archive/raw/run"
    raw.mkdir(parents=True)
    database = raw / "events.db"
    wal = raw / "events.db-wal"
    connection = sqlite3.connect(database)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA wal_autocheckpoint=0")
        connection.execute("CREATE TABLE events(id INTEGER PRIMARY KEY, value TEXT)")
        connection.executemany("INSERT INTO events(value) VALUES (?)", [("first",), ("second",)])
        connection.commit()
        (raw / "trajectory.json").write_text('{"step":2}')
        original = source_identity(raw)
        before = dict(main=descriptor(database), wal=descriptor(wal))
        assert connection.execute("PRAGMA wal_checkpoint(RESTART)").fetchone()[0] == 0
        after = dict(main=descriptor(database), wal=descriptor(wal))
        assert before["wal"]["sha256"] == after["wal"]["sha256"]
        alone = tmp_path / "main-alone.db"
        shutil.copyfile(database, alone)
        with sqlite3.connect(alone.as_uri() + "?immutable=1", uri=True) as check:
            assert check.execute("SELECT COUNT(*) FROM events").fetchone() == (2,)
        catalog = tmp_path / "archive/repair/catalog.json"
        catalog.parent.mkdir()
        catalog.write_text(json.dumps(dict(
            schema="ehk-sqlite-repair-catalog/v1", root="..", repairs=[dict(
                database="raw/run/events.db", before=before, after=after,
                proof=dict(main_alone_matches=True, retained_wal_matches=True,
                           integrity_check="ok", foreign_key_check=[], logical_sha256=fingerprint(["first", "second"])),
            )],
        )))
        yield raw, original, catalog
    finally:
        connection.close()


def test_old_identity_needs_explicit_receipt_and_wal_becomes_optional(repaired, monkeypatch):
    raw, original, catalog = repaired
    with pytest.raises(ValueError, match="size|SHA256"):
        authenticate_source_identity(original, raw)
    monkeypatch.setenv("EHK_SQLITE_REPAIR_RECEIPTS", str(catalog))
    current = authenticate_source_identity(original, raw)
    assert "events.db-wal" not in {item.path for item in current.files}
    assert current.fingerprint != original.fingerprint
    authenticate_source_identity(current, raw)
    # Delete WAL only in a disconnected copy, never under its live writer.
    moved = catalog.parent.parent.parent / "moved"
    shutil.copytree(catalog.parent.parent, moved)
    (moved / "raw/run/events.db-wal").unlink()
    monkeypatch.setenv("EHK_SQLITE_REPAIR_RECEIPTS", str(moved / "repair/catalog.json"))
    assert authenticate_source_identity(original, moved / "raw/run").fingerprint == current.fingerprint
    assert authenticate_source_identity(current, moved / "raw/run").fingerprint == current.fingerprint


def test_repair_accepts_bound_legacy_descriptor(repaired, monkeypatch):
    raw, original, catalog = repaired
    legacy_files = tuple(replace(item, sha256=None) for item in original.files)
    legacy = replace(original, files=legacy_files, fingerprint=fingerprint(legacy_files), identity_method="legacy")
    monkeypatch.setenv("EHK_SQLITE_REPAIR_RECEIPTS", str(catalog))
    authenticate_source_identity(legacy, raw)
    invalid_files = tuple(replace(item, mtime_ns=item.mtime_ns + 1) if item.path == "events.db" else item
                          for item in legacy_files)
    with pytest.raises(ValueError):
        authenticate_source_identity(replace(legacy, files=invalid_files), raw)


def test_no_missing_unrelated_member_is_accepted(repaired, monkeypatch):
    raw, original, catalog = repaired
    moved = catalog.parent.parent.parent / "missing"
    shutil.copytree(catalog.parent.parent, moved)
    (moved / "raw/run/trajectory.json").unlink()
    monkeypatch.setenv("EHK_SQLITE_REPAIR_RECEIPTS", str(moved / "repair/catalog.json"))
    with pytest.raises(ValueError, match="file set"):
        authenticate_source_identity(original, moved / "raw/run")


def test_appledouble_tree_is_excluded_from_source_identity(tmp_path):
    (tmp_path / "payload").write_bytes(b"observations")
    original = source_identity(tmp_path)
    (tmp_path / "__MACOSX/nested").mkdir(parents=True)
    (tmp_path / "__MACOSX/nested/unprefixed").write_bytes(b"metadata")
    (tmp_path / "._directory").mkdir()
    (tmp_path / "._directory/payload").write_bytes(b"metadata")
    (tmp_path / "._payload").write_bytes(b"metadata")
    assert source_identity(tmp_path).fingerprint == original.fingerprint


def test_analysis_binding_sources_exclude_appledouble_without_dropping_python_sources(tmp_path, monkeypatch):
    import smp_bindings

    bindings = tmp_path / "bindings"
    bindings.mkdir()
    initializer, reader = bindings / "__init__.py", bindings / "reader.py"
    initializer.write_text("# public package\n", encoding="utf-8")
    reader.write_text("# scientific reader\n", encoding="utf-8")
    (bindings / "._reader.py").write_bytes(b"AppleDouble metadata")
    (bindings / ".DS_Store").write_bytes(b"directory metadata")
    (bindings / "__MACOSX").mkdir()
    (bindings / "__MACOSX/reader.py").write_bytes(b"archive metadata")
    monkeypatch.setattr(smp_bindings, "__file__", str(initializer))

    protocol = analysis_protocol()

    assert protocol.binding_sources == {path.name: sha(path) for path in (initializer, reader)}


@pytest.mark.parametrize("member", ["events.db", "events.db-wal", "trajectory.json"])
def test_repair_cannot_hide_subsequent_edits(repaired, monkeypatch, member):
    raw, original, catalog = repaired
    # Keep the live fixture intact; corrupt a disconnected copy.
    moved = catalog.parent.parent.parent / "edited"
    shutil.copytree(catalog.parent.parent, moved)
    target = moved / "raw/run" / member
    info = target.stat()
    data = bytearray(target.read_bytes())
    data[-1] ^= 1
    target.write_bytes(data)
    os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns))
    monkeypatch.setenv("EHK_SQLITE_REPAIR_RECEIPTS", str(moved / "repair/catalog.json"))
    with pytest.raises(ValueError, match="changed"):
        authenticate_source_identity(original, moved / "raw/run")


@pytest.mark.parametrize("change", ["absolute", "escape", "duplicate", "incomplete"])
def test_invalid_catalog_cannot_authorize_a_repair(repaired, monkeypatch, change):
    raw, original, catalog = repaired
    data = json.loads(catalog.read_text())
    entry = data["repairs"][0]
    if change == "absolute":
        entry["database"] = "L:/raw/events.db"
    elif change == "escape":
        entry["database"] = "../events.db"
    elif change == "duplicate":
        data["repairs"].append(entry.copy())
    else:
        entry["proof"]["main_alone_matches"] = False
    catalog.write_text(json.dumps(data))
    monkeypatch.setenv("EHK_SQLITE_REPAIR_RECEIPTS", str(catalog))
    with pytest.raises(ValueError):
        authenticate_source_identity(original, raw)


def test_catalog_resolves_only_selected_database_paths(repaired, monkeypatch):
    raw, original, catalog = repaired
    data = json.loads(catalog.read_text())
    prototype = data["repairs"][0]
    for index in range(100):
        data["repairs"].append(dict(prototype, database=f"unrelated/run-{index}/events.db"))
    catalog.write_text(json.dumps(data))
    monkeypatch.setenv("EHK_SQLITE_REPAIR_RECEIPTS", str(catalog))
    resolve = type(raw).resolve
    unrelated = []

    def counted(path, *args, **kwargs):
        if "unrelated" in path.parts:
            unrelated.append(path)
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(type(raw), "resolve", counted)
    authenticate_source_identity(original, raw)
    assert not unrelated


def test_selected_database_symlink_cannot_escape_repair_root(repaired, tmp_path, monkeypatch):
    raw, _, catalog = repaired
    copied = tmp_path / "aliased"
    shutil.copytree(catalog.parent.parent, copied)
    database = copied / "raw/run/events.db"
    outside = tmp_path / "outside.db"
    shutil.copyfile(database, outside)
    database.unlink()
    try:
        database.symlink_to(outside)
    except OSError:
        pytest.skip("creating symlinks is unavailable")
    monkeypatch.setenv("EHK_SQLITE_REPAIR_RECEIPTS", str(copied / "repair/catalog.json"))
    with pytest.raises(ValueError, match="aliases or escapes"):
        source_identity(database.parent)


def test_selected_database_is_checked_against_current_filesystem(repaired, tmp_path, monkeypatch):
    raw, _, catalog = repaired
    monkeypatch.setenv("EHK_SQLITE_REPAIR_RECEIPTS", str(catalog))
    resolve = type(raw).resolve
    database = raw / "events.db"

    def redirected(path, *args, **kwargs):
        return tmp_path / "outside.db" if path == database else resolve(path, *args, **kwargs)

    monkeypatch.setattr(type(raw), "resolve", redirected)
    with pytest.raises(ValueError, match="aliases or escapes"):
        source_identity(raw)
