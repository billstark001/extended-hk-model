"""Real SQLite WAL publication, ownership, transaction and close contracts."""

import hashlib
import os
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from common.storage import sqlite_lifecycle as storage
from common.storage.documents import DocumentStore, DocumentWriter
from common.storage.tables import RowTables


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class BackupProxy:
    def __init__(self, connection, action):
        self.connection, self.action = connection, action

    def __getattr__(self, name):
        return getattr(self.connection, name)

    def backup(self, target, **options):
        return self.action(self.connection, target, options)


def leaves(error):
    if isinstance(error, BaseExceptionGroup):
        return [item for child in error.exceptions for item in leaves(child)]
    return [error]


def test_seal_rejects_busy_reader_then_checkpoints_without_truncating_or_disabling_wal(tmp_path):
    source, copy = tmp_path / 'source.sqlite', tmp_path / 'main-only.sqlite'
    with DocumentStore(source) as store:
        store.connection.execute('PRAGMA wal_autocheckpoint=0')
        store.connection.execute('PRAGMA busy_timeout=0')
        store.put('data', 'one', {'value': 1})
        reader = sqlite3.connect(source.as_uri() + '?mode=ro', uri=True, timeout=0)
        try:
            reader.execute('BEGIN')
            assert reader.execute('SELECT count(*) FROM documents').fetchone()[0] == 1
            store.put('data', 'two', {'value': 2})
            wal = Path(str(source) + '-wal')
            size = wal.stat().st_size
            with pytest.raises(sqlite3.OperationalError, match='checkpoint incomplete.*busy=1'):
                store.seal()
            assert store.connection.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
            assert store.get('data', 'two') == {'value': 2}
            assert reader.execute('SELECT count(*) FROM documents').fetchone()[0] == 1
        finally:
            reader.close()
        sealed = store.seal()
        assert sealed['journal_mode'] == 'wal'
        assert sealed['wal_frames'] == sealed['checkpointed_frames'] >= 0
        assert wal.stat().st_size == size > 0
        shutil.copyfile(source, copy)
        with DocumentStore(copy, readonly=True) as reader:
            assert reader.get('data', 'one') == {'value': 1}
            assert reader.get('data', 'two') == {'value': 2}
    assert source.read_bytes()[18:20] == b'\x02\x02'


def test_pending_source_write_is_neither_committed_nor_rolled_back_by_seal_or_backup(tmp_path):
    source, output = tmp_path / 'source.sqlite', tmp_path / 'output/copy.sqlite'
    with DocumentStore(source) as store:
        store.put('data', 'committed', {'value': 1})
        store.connection.execute("INSERT INTO documents VALUES('data','pending','{}',1)")
        assert store.connection.in_transaction
        with pytest.raises(ValueError, match='source transaction'):
            store.backup(output)
        with pytest.raises(ValueError, match='source transaction'):
            store.seal()
        assert store.connection.in_transaction
        assert store.get('data', 'pending') == {}
        assert not output.parent.exists()
        with DocumentStore(source, readonly=True) as reader:
            assert reader.get('data', 'pending') is None
        store.connection.rollback()


@pytest.mark.parametrize('backend', ['documents', 'rows'])
def test_writer_close_fails_when_reader_blocks_seal_and_keeps_committed_wal_data(tmp_path, backend):
    source = tmp_path / 'source.sqlite'
    if backend == 'documents':
        store = DocumentStore(source)

        def add(key):
            store.put('data', str(key), {'value': key})

        table = 'documents'
    else:
        store = RowTables(source)
        store.connection.execute('PRAGMA journal_mode=WAL')
        table = 'data'

        def add(key):
            store.append('data', [dict(value=key)])
            store.commit()

    store.connection.execute('PRAGMA busy_timeout=0')
    store.connection.execute('PRAGMA wal_autocheckpoint=0')
    add(1)
    reader = sqlite3.connect(source.as_uri() + '?mode=ro', uri=True, timeout=0)
    reader.execute('BEGIN')
    assert reader.execute('SELECT count(*) FROM ' + table).fetchone()[0] == 1
    add(2)
    try:
        for _ in range(2):
            with pytest.raises(sqlite3.OperationalError, match='checkpoint incomplete'):
                store.close()
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            store.connection.execute('SELECT 1')
        assert Path(str(source) + '-wal').stat().st_size > 0
        with sqlite3.connect(source.as_uri() + '?mode=ro', uri=True) as latest:
            assert latest.execute('SELECT count(*) FROM ' + table).fetchone()[0] == 2
    finally:
        reader.close()
    # A fresh explicit lifecycle can retry sealing without rerunning the work.
    with DocumentStore(source) if backend == 'documents' else RowTables(source) as retry:
        assert retry.connection.execute('SELECT count(*) FROM ' + table).fetchone()[0] == 2
    shutil.copyfile(source, tmp_path / 'main-only.sqlite')
    with sqlite3.connect(tmp_path / 'main-only.sqlite') as copy:
        assert copy.execute('SELECT count(*) FROM ' + table).fetchone()[0] == 2


@pytest.mark.parametrize('backend', [DocumentStore, RowTables])
def test_readonly_close_never_requests_checkpoint_and_leaves_source_bytes(tmp_path, monkeypatch, backend):
    source = tmp_path / 'source.sqlite'
    with DocumentStore(source) as writer:
        writer.put('data', 'one', {'value': 1})
        if backend is RowTables:
            writer.connection.execute('PRAGMA user_version=2')
        readonly = backend(source, readonly=True)
        readonly.connection.execute('BEGIN')
        readonly.connection.execute('SELECT count(*) FROM documents').fetchone()
        before = digest(source), digest(Path(str(source) + '-wal'))
        monkeypatch.setattr(readonly, 'seal', lambda: pytest.fail('readonly close requested checkpoint'))
        readonly.close()
        assert (digest(source), digest(Path(str(source) + '-wal'))) == before


@pytest.mark.parametrize('backend', ['documents', 'rows'])
def test_close_with_pending_transaction_reports_failure_releases_and_never_commits(tmp_path, backend):
    source = tmp_path / 'source.sqlite'
    if backend == 'documents':
        store = DocumentStore(source)
        store.put('data', 'committed', {'value': 1})
        store.connection.execute("INSERT INTO documents VALUES('data','pending','{}',1)")
        table = 'documents'
    else:
        store = RowTables(source)
        store.append('data', [dict(value=1)])
        store.commit()
        store.append('data', [dict(value=2)])
        table = 'data'
    assert store.connection.in_transaction
    for _ in range(2):
        with pytest.raises(ValueError, match='source transaction'):
            store.close()
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        store.connection.execute('SELECT 1')
    with sqlite3.connect(source) as check:
        assert check.execute('SELECT count(*) FROM ' + table).fetchone()[0] == 1


@pytest.mark.parametrize('backend', ['documents', 'rows'])
def test_readonly_snapshot_backup_preserves_transaction_and_exact_snapshot(tmp_path, backend):
    source, destination = tmp_path / 'source #&.sqlite', tmp_path / 'copy #&.sqlite'
    if backend == 'documents':
        writer = DocumentStore(source)
        writer.put('data', 'one', {'value': 1})
        reader = DocumentStore(source, readonly=True)
        def count(owner):
            return owner.connection.execute('SELECT count(*) FROM documents').fetchone()[0]

        def add():
            writer.put('data', 'two', {'value': 2})
    else:
        writer = RowTables(source, schema_version=7)
        writer.connection.execute('PRAGMA journal_mode=WAL')
        writer.append('data', [dict(value=1)])
        writer.commit()
        reader = RowTables(source, readonly=True, schema_version=7)
        def count(owner):
            return owner.count('data')

        def add():
            writer.append('data', [dict(value=2)])
            writer.commit()

    try:
        reader.connection.execute('BEGIN')
        assert count(reader) == 1
        add()
        wal = Path(str(source) + '-wal')
        before = digest(source), digest(wal)
        result = reader.backup(destination)
        assert result['published'] and result['journal_mode'] == 'wal'
        assert reader.connection.in_transaction and count(reader) == 1
        assert count(writer) == 2
        assert (digest(source), digest(wal)) == before
        with sqlite3.connect(destination) as copy:
            table = 'documents' if backend == 'documents' else 'data'
            assert copy.execute('SELECT count(*) FROM ' + table).fetchone()[0] == 1
            assert copy.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
            if backend == 'rows':
                assert copy.execute('PRAGMA user_version').fetchone()[0] == 7
    finally:
        reader.close()
        writer.close()


def test_backup_includes_latest_wal_and_delete_format_is_explicit(tmp_path):
    source = tmp_path / 'source.sqlite'
    with DocumentStore(source) as store:
        store.connection.execute('PRAGMA wal_autocheckpoint=0')
        store.put('data', 'latest', {'value': 19})
        assert Path(str(source) + '-wal').stat().st_size > 0
        for mode in ('preserve', 'delete'):
            destination = tmp_path / (mode + '.sqlite')
            receipt = store.backup(destination, journal_mode=mode)
            assert receipt['published'] and not receipt['cleanup_pending']
            with DocumentStore(destination, readonly=True) as copy:
                assert copy.get('data', 'latest') == {'value': 19}
                assert copy.connection.execute('PRAGMA journal_mode').fetchone()[0] == ('wal' if mode == 'preserve' else 'delete')
        assert store.connection.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'


def test_same_file_hardlink_and_source_sidecars_are_never_backup_targets(tmp_path):
    source = tmp_path / 'source.sqlite'
    with DocumentStore(source) as store:
        store.put('data', 'one', {'value': 1})
        alias = tmp_path / 'alias.sqlite'
        os.link(source, alias)
        before = digest(source)
        for target in (source, alias, Path(str(source) + '-wal'), Path(str(source) + '-journal')):
            with pytest.raises(ValueError, match='differ from source'):
                store.backup(target)
        assert digest(source) == before


def test_existing_target_requires_exact_owner_token_and_no_live_sidecars(tmp_path):
    source, target = tmp_path / 'source.sqlite', tmp_path / 'target.sqlite'
    target.write_bytes(b'previous owned output')
    expected = digest(target)
    with DocumentStore(source) as store:
        store.put('data', 'one', {'value': 1})
        with pytest.raises(FileExistsError):
            store.backup(target)
        with pytest.raises(ValueError, match='expected SHA256'):
            store.backup(target, expected_destination_sha256='0' * 64)
        wal = Path(str(target) + '-wal')
        wal.touch()
        with pytest.raises(ValueError, match='sidecars'):
            store.backup(target, expected_destination_sha256=expected)
        assert digest(target) == expected and wal.exists()
        wal.unlink()
        assert store.backup(target, expected_destination_sha256=expected)['published']
    with DocumentStore(target, readonly=True) as copy:
        assert copy.get('data', 'one') == {'value': 1}


def test_owned_replacement_authenticates_under_lock_and_before_publication_only(tmp_path, monkeypatch):
    source, target = tmp_path / 'source.sqlite', tmp_path / 'target.sqlite'
    target.write_bytes(b'old owned output' * 4096)
    expected = digest(target)
    actual_hash, reads = storage._hash, []

    def measured_hash(path):
        reads.append((path, path.stat().st_size))
        return actual_hash(path)

    with DocumentStore(source) as store:
        store.put('data', 'one', {'value': 1})
        monkeypatch.setattr(storage, '_hash', measured_hash)
        with pytest.raises(ValueError, match='expected SHA256'):
            store.backup(target, expected_destination_sha256='0' * 64)
        assert len(reads) == 1
        assert digest(target) == expected
        assert (tmp_path / '.target.sqlite.backup.lock').exists()
        assert not list(tmp_path.glob('.target.sqlite.backup-*'))
        reads.clear()
        assert store.backup(target, expected_destination_sha256=expected)['published']
        assert reads == [(target, len(b'old owned output') * 4096)] * 2
    with DocumentStore(target, readonly=True) as copy:
        assert copy.get('data', 'one') == {'value': 1}


def test_partial_backup_failure_keeps_previous_target_and_closes_owned_temporary(tmp_path):
    source, target = tmp_path / 'source.sqlite', tmp_path / 'target.sqlite'
    target.write_bytes(b'previous output')
    before = digest(target)

    def fail(connection, temporary, options):
        temporary.execute('CREATE TABLE incomplete(value)')
        raise sqlite3.OperationalError('copy failed after starting')

    with DocumentStore(source) as store:
        proxy = BackupProxy(store.connection, fail)
        with pytest.raises(sqlite3.OperationalError, match='copy failed'):
            storage.backup_database(proxy, source, target, expected_destination_sha256=before)
    assert digest(target) == before
    assert not list(tmp_path.glob('.target.sqlite.backup-*'))


def test_close_failure_before_publication_is_not_reported_as_success(tmp_path, monkeypatch):
    source, target = tmp_path / 'source.sqlite', tmp_path / 'target.sqlite'
    target.write_bytes(b'previous output')
    expected = digest(target)
    original_connect = sqlite3.connect
    closed = []

    class Connection(sqlite3.Connection):
        def close(self):
            super().close()
            closed.append(True)
            raise sqlite3.OperationalError('target close failed')

    with DocumentStore(source) as store:
        store.put('data', 'one', {'value': 1})
        with monkeypatch.context() as patch:
            patch.setattr(storage.sqlite3, 'connect', lambda *args, **kwargs: original_connect(*args, **kwargs, factory=Connection))
            with pytest.raises(sqlite3.OperationalError, match='target close failed'):
                store.backup(target, expected_destination_sha256=expected)
    assert closed == [True] and digest(target) == expected
    assert not list(tmp_path.glob('.target.sqlite.backup-*'))


def test_backup_and_target_close_failures_are_both_visible(tmp_path, monkeypatch):
    source, target = tmp_path / 'source.sqlite', tmp_path / 'target.sqlite'
    target.write_bytes(b'previous output')
    before = digest(target)
    connect = sqlite3.connect

    class Connection(sqlite3.Connection):
        def close(self):
            super().close()
            raise sqlite3.OperationalError('target close failed')

    def fail(connection, temporary, options):
        raise sqlite3.OperationalError('source backup failed')

    with DocumentStore(source) as store:
        with monkeypatch.context() as patch:
            patch.setattr(storage.sqlite3, 'connect', lambda *args, **kwargs: connect(*args, **kwargs, factory=Connection))
            with pytest.raises(ExceptionGroup) as caught:
                storage.backup_database(BackupProxy(store.connection, fail), source, target,
                                        expected_destination_sha256=before)
    messages = [str(error) for error in leaves(caught.value)]
    assert 'source backup failed' in messages and 'target close failed' in messages
    assert digest(target) == before


def test_published_backup_keeps_unrecognized_temporary_files_without_recursive_cleanup(tmp_path):
    source, target = tmp_path / 'source.sqlite', tmp_path / 'target.sqlite'
    extra = []

    def add_extra(connection, temporary, options):
        connection.backup(temporary, **options)
        directory = Path(temporary.execute('PRAGMA database_list').fetchone()[2]).parent
        unrelated = directory / 'unrecognized.txt'
        unrelated.write_text('retain this file', encoding='utf-8')
        extra.append(unrelated)

    with DocumentStore(source) as store:
        store.put('data', 'one', {'value': 1})
        result = storage.backup_database(BackupProxy(store.connection, add_extra), source, target)
    assert result['published'] and result['cleanup_pending'] == extra[0].parent.name
    assert extra[0].read_text(encoding='utf-8') == 'retain this file'
    with DocumentStore(target, readonly=True) as copy:
        assert copy.get('data', 'one') == {'value': 1}


def test_target_change_during_backup_is_preserved(tmp_path):
    source, target = tmp_path / 'source.sqlite', tmp_path / 'target.sqlite'
    target.write_bytes(b'owned old output')
    expected = digest(target)

    def race(connection, temporary, options):
        connection.backup(temporary, **options)
        target.write_bytes(b'new unrelated owner')

    with DocumentStore(source) as store:
        with pytest.raises(ValueError, match='expected SHA256'):
            storage.backup_database(BackupProxy(store.connection, race), source, target,
                                    expected_destination_sha256=expected)
    assert target.read_bytes() == b'new unrelated owner'


def test_new_target_appearing_at_atomic_publish_is_not_overwritten(tmp_path, monkeypatch):
    source, target = tmp_path / 'source.sqlite', tmp_path / 'target.sqlite'
    operation = 'rename' if os.name == 'nt' else 'link'
    publish = getattr(os, operation)

    def race(temporary, destination):
        Path(destination).write_bytes(b'other owner arrived')
        return publish(temporary, destination)

    with DocumentStore(source) as store:
        monkeypatch.setattr(storage.os, operation, race)
        with pytest.raises(FileExistsError):
            store.backup(target)
    assert target.read_bytes() == b'other owner arrived'


def test_competing_backup_owner_cannot_replace_with_a_stale_token(tmp_path):
    source, target = tmp_path / 'source.sqlite', tmp_path / 'target.sqlite'
    with DocumentStore(source) as store:
        store.put('data', 'one', {'value': 1})
    target.write_bytes(b'previous owned output')
    expected = digest(target)
    entered, release = Event(), Event()

    def first():
        with DocumentStore(source, readonly=True) as store:
            def wait(connection, temporary, options):
                entered.set()
                assert release.wait(10)
                connection.backup(temporary, **options)
            return storage.backup_database(BackupProxy(store.connection, wait), source, target,
                readonly=True, expected_destination_sha256=expected, busy_timeout=0)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(first)
        assert entered.wait(10)
        try:
            with DocumentStore(source, readonly=True) as second:
                with pytest.raises(RuntimeError, match='busy'):
                    second.backup(target, expected_destination_sha256=expected, busy_timeout=0)
            assert digest(target) == expected
        finally:
            release.set()
        assert pending.result(timeout=10)['published']


def test_writer_close_error_reaches_caller_once_and_preserves_body_error(tmp_path, monkeypatch):
    actual_close = DocumentStore.close
    calls = []

    def fail(store):
        actual_close(store)
        calls.append(store.path)
        raise sqlite3.OperationalError('worker close failed')

    monkeypatch.setattr(DocumentStore, 'close', fail)
    writer = DocumentWriter(tmp_path / 'first.sqlite')
    writer.put('data', 'one', {'value': 1})
    for _ in range(2):
        with pytest.raises(sqlite3.OperationalError, match='worker close failed'):
            writer.close()
    assert len(calls) == 1 and not writer._thread.is_alive()
    interruption = KeyboardInterrupt('interrupted body')
    with pytest.raises(BaseExceptionGroup) as caught:
        with DocumentWriter(tmp_path / 'second.sqlite'):
            raise interruption
    errors = leaves(caught.value)
    assert interruption in errors and any('worker close failed' in str(error) for error in errors)


@pytest.mark.parametrize('backend', [DocumentStore, RowTables])
def test_store_context_preserves_body_and_close_failures(tmp_path, backend):
    store = backend(tmp_path / 'source.sqlite')
    actual = store.connection

    class Connection:
        def __getattr__(self, name):
            return getattr(actual, name)

        def close(self):
            actual.close()
            raise sqlite3.OperationalError('store close failed')

    store.connection = Connection()
    body_error = ValueError('body failed')
    with pytest.raises(ExceptionGroup) as caught:
        with store:
            raise body_error
    errors = leaves(caught.value)
    assert body_error in errors and any('store close failed' in str(error) for error in errors)


@pytest.mark.parametrize('backend', [DocumentStore, RowTables])
@pytest.mark.parametrize('body_fails', [False, True])
def test_context_cannot_report_success_after_a_caught_close_failure(tmp_path, backend, body_fails):
    store = backend(tmp_path / 'source.sqlite')
    actual = store.connection

    class Connection:
        def __getattr__(self, name):
            return getattr(actual, name)

        def close(self):
            actual.close()
            raise sqlite3.OperationalError('store close failed')

    store.connection = Connection()
    body_error = ValueError('body failed after close')
    with pytest.raises(ExceptionGroup if body_fails else sqlite3.OperationalError) as caught:
        with store:
            with pytest.raises(sqlite3.OperationalError, match='store close failed'):
                store.close()
            if body_fails:
                raise body_error
    errors = leaves(caught.value)
    assert any('store close failed' in str(error) for error in errors)
    if body_fails:
        assert body_error in errors


def test_concurrent_writer_close_never_drops_an_acknowledged_write(tmp_path):
    writer = DocumentWriter(tmp_path / 'concurrent.sqlite')

    def save(index):
        try:
            writer.put('data', str(index), {'value': index})
            return index
        except RuntimeError as error:
            assert 'closed' in str(error)
            return None

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = [pool.submit(save, index) for index in range(12)]
        closed = pool.submit(writer.close)
        results += [pool.submit(save, index) for index in range(12, 48)]
        accepted = {value for result in results if (value := result.result(timeout=10)) is not None}
        closed.result(timeout=10)
    with DocumentStore(writer.path, readonly=True) as reader:
        assert {row['value'] for row in reader.values('data')} == accepted
