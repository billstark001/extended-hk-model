"""Large scientific tables stay below SQLite's per-value limit without losing identity."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from common.storage import documents
from common.storage.tables import TABLE_CHUNK_ROWS, read_document_table, write_document_table
from common.io.json import fingerprint, sha
from common.storage.documents import encode_document
from ehk.analysis.storage import read_table, table_fingerprint, write_table


def sample():
    count = 3*TABLE_CHUNK_ROWS+1
    return pd.DataFrame(dict(seed=np.arange(count, dtype=np.uint64)+np.uint64(2**63+17),
                             value=np.where(np.arange(count) % 3, .125, np.nan),
                             label=['x'*128]*count))


def test_large_table_roundtrips_below_a_reduced_sqlite_value_limit(tmp_path, monkeypatch):
    original = documents.DocumentStore

    class LimitedStore(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)

    monkeypatch.setattr(documents, 'DocumentStore', LimitedStore)
    frame = sample()
    write_table(tmp_path, 'long.csv.gz', frame)
    pd.testing.assert_frame_equal(read_table(tmp_path, 'long.csv.gz'), frame)
    with original(tmp_path/'analysis.sqlite', readonly=True) as store:
        index = store.get('tables', 'long.csv.gz')
        assert index['row_count'] == len(frame) and len(index['chunks']) == 4
        assert len(store.connection.execute('SELECT body FROM documents WHERE namespace=?',
                                           ('table_chunks',)).fetchone()[0]) < 1_000_000


def test_changed_chunk_is_rejected_instead_of_silently_changing_values(tmp_path):
    write_table(tmp_path, 'long', sample())
    with documents.DocumentStore(tmp_path/'analysis.sqlite') as store:
        digest = store.get('tables', 'long')['chunks'][0]
        chunk = store.get('table_chunks', digest)
        chunk['rows'][0][0] += 1
        store.put('table_chunks', digest, chunk)
    with pytest.raises(ValueError, match='changed.*chunk'):
        read_table(tmp_path, 'long')
    with pytest.raises(ValueError, match='changed.*chunk'):
        table_fingerprint(tmp_path, 'long')


def test_chunked_table_matches_its_committed_metric_manifest(tmp_path):
    from experiments.paper.validation.pathway_metrics.alignment.core import _authenticate_files
    from experiments.paper.validation.pathway_metrics.alignment.contracts import ArtifactManifest

    write_table(tmp_path, 'long', sample())
    with documents.DocumentStore(tmp_path/'analysis.sqlite', readonly=True) as store:
        digest = fingerprint(encode_document(store.get('tables', 'long')))
    marker = tmp_path/'source.txt'
    marker.write_text('authenticated source')
    manifest = ArtifactManifest(schema=1, files={'source.txt': sha(marker)}, sqlite_tables={'long': digest})
    _authenticate_files(tmp_path, manifest)


def test_failed_replacement_keeps_the_previous_published_table(tmp_path):
    old = pd.DataFrame(dict(value=[1, 2]))
    write_table(tmp_path, 'table', old)
    with documents.DocumentStore(tmp_path/'analysis.sqlite') as store:
        class FailingWriter:
            def put(self, namespace, key, document):
                if namespace == 'tables':
                    raise OSError('index commit failed')
                store.put(namespace, key, document)

        with pytest.raises(OSError):
            write_document_table(FailingWriter(), 'table', sample())
        pd.testing.assert_frame_equal(read_document_table(store, 'table'), old)
