"""Checked SQLite checkpoints and owned, atomic backup publication.

The caller owns the database lifecycle: sealing is explicit, never an automatic
commit or a request to remove a live WAL. Backup leaves the source connection
and its transaction untouched. Read-only connections may retain a read snapshot;
writable connections must finish their transaction before requesting a backup.
"""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

from common.runtime.locks import file_lock


def _row(connection, statement):
    cursor = connection.execute(statement)
    try:
        return cursor.fetchone()
    finally:
        cursor.close()


def _mode(connection):
    row = _row(connection, "PRAGMA journal_mode")
    if row is None or len(row) != 1 or not isinstance(row[0], str):
        raise sqlite3.DatabaseError("SQLite did not return its journal mode")
    mode = row[0].lower()
    if mode not in ("delete", "truncate", "persist", "memory", "wal", "off"):
        raise sqlite3.DatabaseError("unsupported SQLite journal mode: " + mode)
    return mode


def configure_wal(connection):
    """Configure and verify the WAL/FULL runtime writer contract."""
    row = _row(connection, "PRAGMA journal_mode=WAL")
    if row is None or len(row) != 1 or str(row[0]).lower() != "wal":
        raise sqlite3.DatabaseError("SQLite did not enter WAL mode")
    connection.execute("PRAGMA synchronous=FULL").close()
    if _row(connection, "PRAGMA synchronous")[0] != 2:
        raise sqlite3.DatabaseError("SQLite did not enable FULL synchronization")


def seal_connection(connection) -> dict[str, str | int]:
    """Checkpoint all committed WAL frames without changing journal mode.

    RESTART waits for readers using the WAL; a busy result is a failed seal even
    when SQLite raises no exception. The caller must stop other writers before
    sealing and must not publish completion until this call and close succeed.
    No transaction is committed or rolled back here.
    """
    if connection.in_transaction:
        raise ValueError("finish the source transaction before sealing")
    mode = _mode(connection)
    frames, checkpointed = -1, -1
    if mode == "wal":
        row = _row(connection, "PRAGMA wal_checkpoint(RESTART)")
        if row is None or len(row) != 3 or any(type(value) is not int for value in row):
            raise sqlite3.DatabaseError("SQLite did not return checkpoint status")
        busy, frames, checkpointed = row
        if busy != 0 or frames < 0 or frames != checkpointed:
            raise sqlite3.OperationalError(
                f"SQLite checkpoint incomplete: busy={busy}, frames={frames}, checkpointed={checkpointed}"
            )
        if _mode(connection) != mode:
            raise sqlite3.DatabaseError("SQLite journal mode changed while sealing")
    return dict(journal_mode=mode, wal_frames=frames, checkpointed_frames=checkpointed)


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _identity(info):
    return info.st_dev, info.st_ino


def _reject_source_alias(source, destination):
    if destination == source or (destination.exists() and destination.samefile(source)):
        raise ValueError("backup destination must differ from source")
    if any(destination == Path(str(source) + suffix) for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("backup destination must differ from source sidecars")


def _destination_state(destination, expected, *, verify_hash=True):
    if not destination.exists():
        if expected is not None:
            raise FileNotFoundError("expected backup destination no longer exists: " + str(destination))
        return None
    if expected is None:
        raise FileExistsError("backup destination already exists; provide its expected SHA256 to replace it")
    if not destination.is_file():
        raise ValueError("backup destination is not a file")
    # Existing sidecars belong to another SQLite lifecycle. Do not delete or
    # replace them, including an empty WAL with a live connection behind it.
    if any(Path(str(destination) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("backup destination has SQLite sidecars; close its owner first")
    before = destination.stat()
    if not verify_hash:
        return None
    digest = _hash(destination)
    after = destination.stat()
    token = (_identity(before), before.st_size, before.st_mtime_ns, digest)
    if token[:3] != (_identity(after), after.st_size, after.st_mtime_ns) or digest != expected:
        raise ValueError("backup destination differs from its expected SHA256")
    return token


def _owned_directory(directory, identity):
    info = directory.lstat()
    if (_identity(info) != identity or directory.is_symlink()
            or getattr(info, "st_file_attributes", 0) & 0x400):
        raise RuntimeError("backup temporary directory ownership changed")


def _cleanup(directory, identity, temporary):
    _owned_directory(directory, identity)
    for path in (temporary, *(Path(str(temporary) + suffix) for suffix in ("-wal", "-shm", "-journal"))):
        path.unlink(missing_ok=True)
    # Never recursively delete unknown files or a directory chosen by a caller.
    directory.rmdir()


def _raise_errors(message, errors):
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise BaseExceptionGroup(message, errors)


def backup_database(connection, source, destination, *, readonly=False,
                    journal_mode="preserve", expected_destination_sha256=None, busy_timeout=5.0) -> dict[str, object]:
    """Publish a complete SQLite backup through a private, owned temporary file.

    New destinations are published without replacement. Replacing an existing
    destination requires its exact SHA and caller-owned, exclusive output scope;
    it is checked again before replacement. Failure before publication leaves
    that destination unchanged. No source transaction or WAL is modified here.
    ``journal_mode='delete'`` is an explicit independent-snapshot format choice;
    the default preserves the source's mode, including WAL.
    """
    if journal_mode not in ("preserve", "delete"):
        raise ValueError("backup journal_mode must be preserve or delete")
    if expected_destination_sha256 is not None and (
            not isinstance(expected_destination_sha256, str) or len(expected_destination_sha256) != 64
            or any(value not in "0123456789abcdef" for value in expected_destination_sha256)):
        raise ValueError("expected destination SHA256 must be lowercase hexadecimal")
    if not isinstance(busy_timeout, (int, float)) or not math.isfinite(busy_timeout) or busy_timeout < 0:
        raise ValueError("backup busy_timeout must be finite and nonnegative")
    if connection.in_transaction and not readonly:
        raise ValueError("commit or roll back the source transaction before backup")
    source = Path(source).resolve()
    requested = Path(destination).absolute()
    if requested.is_symlink():
        raise ValueError("backup destination must not be a symlink")
    destination = requested.resolve()
    _reject_source_alias(source, destination)
    if not source.is_file():
        raise FileNotFoundError("backup source file is not available: " + str(source))
    source_mode = _mode(connection)
    wanted_mode = source_mode if journal_mode == "preserve" else "delete"
    if wanted_mode not in ("wal", "delete"):
        raise ValueError("backup requires WAL or DELETE mode, or an explicit DELETE snapshot")
    # Check target ownership requirements and sidecars before creating a lock.
    # Authenticate bytes under that lock, then again before publication.
    _destination_state(destination, expected_destination_sha256, verify_hash=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # New targets already have an atomic no-replace commit point. Only an
    # explicitly owned replacement needs a persistent cooperating-writer lock;
    # ordinary published bundles must not acquire extra runtime lock members.
    lock = (file_lock(destination.parent / ("." + destination.name + ".backup.lock"), timeout=busy_timeout)
            if expected_destination_sha256 is not None else nullcontext())
    with lock:
        _reject_source_alias(source, destination)
        initial = _destination_state(destination, expected_destination_sha256)
        return _backup_locked(connection, source, destination, wanted_mode,
                              expected_destination_sha256, initial, busy_timeout)


def _backup_locked(connection, source, destination, wanted_mode, expected_destination_sha256,
                   initial, busy_timeout) -> dict[str, object]:
    directory = Path(tempfile.mkdtemp(prefix="." + destination.name + ".backup-", dir=destination.parent))
    directory_identity = _identity(directory.lstat())
    temporary = directory / ".snapshot.sqlite"
    with temporary.open("xb"):
        pass
    temporary_identity = _identity(temporary.stat())
    target, errors, published = None, [], False
    try:
        try:
            target = sqlite3.connect(temporary.as_uri() + "?mode=rw", uri=True)
            # Keep the working copy in WAL even on removable filesystems. Any
            # DELETE conversion happens only if explicitly requested or needed
            # to preserve an already-DELETE source snapshot.
            configure_wal(target)
            started = time.monotonic()

            def progress(status, remaining, total):
                if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) and time.monotonic()-started >= busy_timeout:
                    raise TimeoutError("SQLite backup remained busy")

            connection.backup(target, pages=256, progress=progress, sleep=.05)
            seal_connection(target)
            if wanted_mode != _mode(target):
                row = _row(target, "PRAGMA journal_mode=" + wanted_mode.upper())
                if row is None or row[0].lower() != wanted_mode:
                    raise sqlite3.DatabaseError("backup target journal mode differs from requested mode")
            seal_connection(target)
        except BaseException as error:
            errors.append(error)
        finally:
            if target is not None:
                try:
                    target.close()
                except BaseException as error:
                    errors.append(error)
        _raise_errors("SQLite backup and close failed", errors)
        _owned_directory(directory, directory_identity)
        if temporary.is_symlink() or _identity(temporary.stat()) != temporary_identity:
            raise RuntimeError("backup temporary file ownership changed")
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        _reject_source_alias(source, destination)
        if _destination_state(destination, expected_destination_sha256) != initial:
            raise ValueError("backup destination changed before publication")
        if initial is None:
            if os.name == "nt":
                os.rename(temporary, destination)  # Windows rename never replaces.
                published = True
            else:
                os.link(temporary, destination)  # Atomic no-replace publication.
                published = True
                temporary.unlink()
        else:
            os.replace(temporary, destination)
            published = True
    except BaseException as error:
        errors = [error]
    else:
        errors = []
    try:
        _cleanup(directory, directory_identity, temporary)
    except BaseException as error:
        errors.append(error)
    if published:
        # Publication is the commit point. A later cleanup failure cannot undo
        # a valid snapshot or be reported as if the old destination survived.
        # Leave only our owned temporary directory for a later cleanup attempt.
        return dict(published=True, journal_mode=wanted_mode,
                    path_base="destination_parent",
                    cleanup_pending=directory.name if directory.exists() else None,
                    cleanup_errors=[type(error).__name__ for error in errors])
    _raise_errors("SQLite backup or temporary cleanup failed", errors)
    raise RuntimeError("SQLite backup did not publish a snapshot")
