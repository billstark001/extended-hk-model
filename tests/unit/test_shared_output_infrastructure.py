"""Publication failures must preserve completed scientific products."""
import csv
import sqlite3

import pytest

from common.io.atomic import atomic_path
from common.io.json import atomic_json, read_json
from common.io.tables import write_csv
from common.runtime.locks import file_lock
from common.storage.tables import write_tables


def test_atomic_failure_retains_old_file_and_removes_temporary(tmp_path):
    target = tmp_path / 'record.json'
    atomic_json(target, {'value': 1})
    before = target.read_bytes()
    with pytest.raises(ValueError):
        atomic_json(target, {'value': float('nan')})
    assert target.read_bytes() == before
    with pytest.raises(RuntimeError):
        with atomic_path(target) as staged:
            staged.write_text('unfinished')
            raise RuntimeError('writer failed')
    assert target.read_bytes() == before
    assert list(tmp_path.iterdir()) == [target]


def test_strict_json_and_compact_utf8(tmp_path):
    path = tmp_path / 'record.json'
    atomic_json(path, {'label': '群体'}, compact=True)
    assert path.read_text(encoding='utf-8') == '{"label":"群体"}\n'
    assert read_json(path) == {'label': '群体'}
    path.write_text('{"value":NaN}')
    with pytest.raises(ValueError, match='Nonfinite'):
        read_json(path)


def test_csv_and_sqlite_keep_zero_missing_and_structured_values(tmp_path):
    path = tmp_path / 'rows.csv'
    write_csv(path, [{'zero': 0, 'missing': None, 'items': [1, 2]}])
    with path.open(newline='') as stream:
        assert list(csv.DictReader(stream)) == [{'zero': '0', 'missing': '', 'items': '[1,2]'}]
    before = path.read_bytes()
    with pytest.raises(ValueError, match='nonfinite'):
        write_csv(path, [{'value': float('inf')}])
    assert path.read_bytes() == before
    database = tmp_path / 'analysis.sqlite'
    write_tables(database, {'summary': [{'zero': 0, 'missing': None}], 'empty': []})
    with sqlite3.connect(database) as connection:
        assert connection.execute('SELECT * FROM summary').fetchall() == [(0, None)]
        assert connection.execute('PRAGMA user_version').fetchone() == (1,)
        assert connection.execute('SELECT * FROM empty').fetchall() == []
    before = database.read_bytes()
    with pytest.raises(TypeError):
        write_tables(database, {'summary': [{'unsupported': []}]})
    assert database.read_bytes() == before


def test_lock_contends_without_writing_and_releases_on_failure(tmp_path):
    path = tmp_path / 'owner.lock'
    path.write_bytes(b'owner evidence')
    with pytest.raises(ValueError):
        with file_lock(path):
            with pytest.raises(RuntimeError, match='busy'):
                with file_lock(path):
                    pytest.fail('second owner entered')
            with pytest.raises(TimeoutError):
                with file_lock(path, timeout=.01):
                    pytest.fail('second owner entered')
            raise ValueError('job failed')
    with file_lock(path, create=False):
        pass
    assert path.read_bytes() == b'owner evidence'
