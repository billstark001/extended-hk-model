"""Bounded SQLite row tables and streaming CSV exports for derived records."""
from __future__ import annotations

import csv
import re
import sqlite3
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import islice
from pathlib import Path
from typing import Any

from common.io.atomic import atomic_path
from common.io.json import fingerprint
from common.storage.documents import encode_document
from common.storage.sqlite_lifecycle import backup_database, seal_connection

TABLE_CHUNK_ROWS = 4096
ROW_DOCUMENT_FORMAT = "typed-row-chunks-v1"
ROW_DOCUMENT_CHUNKS = "derived-row-chunks-v1"


def empty_row_documents():
    """A typed, bounded row stream whose chunks live in the same document store."""
    return {"format": ROW_DOCUMENT_FORMAT, "columns": [], "row_count": 0, "chunks": []}


def append_row_documents(store, document, rows, *, chunk_rows=TABLE_CHUNK_ROWS):
    """Append bounded chunks, preserving scalar types and optional column unions.

    A caller publishes the returned index only after its complete computation.
    The content-addressed chunks alone never mark an artifact as complete.
    """
    if document.get("format") != ROW_DOCUMENT_FORMAT or chunk_rows < 1:
        raise ValueError("typed row document format and positive chunk size required")
    result = {**document, "columns": list(document["columns"]), "chunks": list(document["chunks"])}
    iterator = iter(rows)
    while batch := list(islice(iterator, chunk_rows)):
        if any(not isinstance(row, Mapping) or any(not isinstance(key, str) for key in row) for row in batch):
            raise TypeError("table rows must be mappings with string column names")
        columns = list(dict.fromkeys(key for row in batch for key in row))
        for column in columns:
            if column not in result["columns"]:
                result["columns"].append(column)
        chunk = {"columns": columns, "rows": [[row.get(column) for column in columns] for row in batch]}
        digest = fingerprint(encode_document(chunk))
        store.put(ROW_DOCUMENT_CHUNKS, digest, chunk)
        result["chunks"].append(digest)
        result["row_count"] += len(batch)
    return result


def write_row_documents(store, rows, *, chunk_rows=TABLE_CHUNK_ROWS):
    """Consume an iterable once without materializing the complete table."""
    return append_row_documents(store, empty_row_documents(), rows, chunk_rows=chunk_rows)


def iter_row_documents(store, document):
    """Authenticate each typed chunk and stream rows in their recorded order."""
    if document.get("format") != ROW_DOCUMENT_FORMAT:
        raise ValueError("unsupported typed row document format")
    columns = document["columns"]
    if len(set(columns)) != len(columns) or any(not isinstance(column, str) for column in columns):
        raise ValueError("invalid typed table columns")
    count = 0
    for digest in document["chunks"]:
        chunk = store.get(ROW_DOCUMENT_CHUNKS, digest)
        if chunk is None or fingerprint(encode_document(chunk)) != digest:
            raise ValueError("missing or changed typed table chunk: " + digest)
        chunk_columns = chunk["columns"]
        if len(set(chunk_columns)) != len(chunk_columns) or not set(chunk_columns).issubset(columns):
            raise ValueError("typed table chunk columns differ from index")
        for cells in chunk["rows"]:
            if len(cells) != len(chunk_columns):
                raise ValueError("typed table row width differs from index")
            row = dict(zip(chunk_columns, cells))
            count += 1
            yield {column: row.get(column) for column in columns}
    if count != document["row_count"]:
        raise ValueError("typed table row count differs from index")


def row_documents_fingerprint(store, document):
    """Hash a validated logical table independently of database file packaging."""
    for _ in iter_row_documents(store, document):
        pass
    return fingerprint(document)


def write_document_table(writer, name, frame):
    """Publish a table index only after its bounded, content-addressed chunks commit."""
    columns = list(frame.columns)
    if len(frame) <= TABLE_CHUNK_ROWS:
        writer.put('tables', name, dict(columns=columns, rows=frame.to_dict('records')))
        return
    chunks = []
    for start in range(0, len(frame), TABLE_CHUNK_ROWS):
        # Explicit object conversion preserves large integer identities in mixed frames.
        chunk = dict(rows=frame.iloc[start:start+TABLE_CHUNK_ROWS].to_numpy(dtype=object).tolist())
        digest = fingerprint(encode_document(chunk))
        writer.put('table_chunks', digest, chunk)
        chunks.append(digest)
    writer.put('tables', name, dict(format='row-chunks-v1', columns=columns,
                                   row_count=len(frame), chunks=chunks))


def _table_chunks(store, name, document):
    if document['format'] != 'row-chunks-v1':
        raise ValueError(f'unsupported analysis table format: {name}')
    count = 0
    for digest in document['chunks']:
        chunk = store.get('table_chunks', digest)
        if chunk is None or fingerprint(encode_document(chunk)) != digest:
            raise ValueError(f'missing or changed analysis table chunk: {name}')
        rows = chunk['rows']
        if any(len(row) != len(document['columns']) for row in rows):
            raise ValueError(f'analysis table row width differs: {name}')
        count += len(rows)
        yield rows
    if count != document['row_count']:
        raise ValueError(f'analysis table row count differs: {name}')


def read_document_table(store, name):
    """Read and authenticate an indexed table; never substitute a CSV export."""
    import pandas as pd

    document = store.get('tables', name)
    if document is None:
        raise ValueError(f'missing analysis table: {name}')
    if document.get('format') == ROW_DOCUMENT_FORMAT:
        return pd.DataFrame.from_records(iter_row_documents(store, document), columns=document['columns'])
    if 'format' not in document:
        return pd.DataFrame(document['rows'], columns=document['columns'])
    rows = (row for chunk in _table_chunks(store, name, document) for row in chunk)
    return pd.DataFrame.from_records(rows, columns=document['columns'])


def document_table_fingerprint(store, name):
    """Authenticate chunks with bounded memory and hash the published table index."""
    document = store.get('tables', name)
    if document is None:
        raise ValueError(f'missing analysis table: {name}')
    if document.get('format') == ROW_DOCUMENT_FORMAT:
        return row_documents_fingerprint(store, document)
    if 'format' in document:
        for _ in _table_chunks(store, name, document):
            pass
    return fingerprint(encode_document(document))


def _identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError("invalid table/column identifier")
    return '"' + value + '"'


class RowTables:
    """One record per row; no serialized table documents or whole-table lists."""

    def __init__(self, path: Path, *, readonly: bool = False, schema_version: int = 2):
        self.path, self.readonly = Path(path).resolve(), readonly
        if not readonly:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True) if readonly else sqlite3.connect(self.path)
        self._closed = False
        self._close_error: BaseException | None = None
        self._initialized = False
        try:
            self.connection.row_factory = sqlite3.Row
            actual = self.connection.execute("PRAGMA user_version").fetchone()[0]
            populated = self.connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1").fetchone()
            if actual != schema_version and (readonly or populated is not None):
                raise ValueError("derived row-table schema differs; use a new analysis directory")
            if not readonly:
                self.connection.execute(f"PRAGMA user_version={int(schema_version)}")
                self.connection.execute("PRAGMA temp_store=FILE")
            self._initialized = True
        except BaseException as error:
            try:
                self.close()
            except BaseException as close_error:
                raise BaseExceptionGroup("row-table initialization and close failed", [error, close_error]) from None
            raise
        self._columns: dict[str, list[str]] = {}

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        errors = []
        if not self._closed:
            try:
                self.connection.commit() if kind is None else self.connection.rollback()
            except BaseException as error:
                errors.append(error)
        try:
            self.close()
        except BaseException as error:
            errors.append(error)
        if errors:
            if value is not None:
                errors.insert(0, value)
            if len(errors) == 1:
                raise errors[0]
            raise BaseExceptionGroup("row-table transaction and close failed", errors) from None

    def close(self) -> None:
        """Seal committed data and close, reporting any unfinished write transaction."""
        if not self._closed:
            errors = []
            if not self.readonly and self._initialized:
                try:
                    self.seal()
                except BaseException as error:
                    errors.append(error)
            try:
                self.connection.close()
            except BaseException as error:
                errors.append(error)
            self._closed = True
            if errors:
                self._close_error = (errors[0] if len(errors) == 1 else
                                     BaseExceptionGroup("row-table seal and close failed", errors))
        if self._close_error is not None:
            raise self._close_error

    def columns(self, name: str) -> list[str]:
        if name not in self._columns:
            self._columns[name] = [row[1] for row in self.connection.execute(f"PRAGMA table_info({_identifier(name)})")
                                   if row[1] != "_row_id"]
        return self._columns[name]

    def ensure(self, name: str) -> None:
        if self.readonly:
            raise ValueError("row tables are read-only")
        self.connection.execute(f"CREATE TABLE IF NOT EXISTS {_identifier(name)} (_row_id INTEGER PRIMARY KEY)")

    def reset(self, name: str) -> None:
        if self.readonly:
            raise ValueError("row tables are read-only")
        self.connection.execute(f"DROP TABLE IF EXISTS {_identifier(name)}")
        self._columns.pop(name, None)
        self.ensure(name)

    def append(self, name: str, rows: Iterable[Mapping[str, Any]], *, batch_size: int = 512) -> int:
        """Consume a bounded batch at a time, preserving optional scalar fields."""
        if batch_size < 1:
            raise ValueError("positive batch size required")
        self.ensure(name)
        columns = self.columns(name)
        iterator, count = iter(rows), 0
        while batch := list(islice(iterator, batch_size)):
            new = sorted({key for row in batch for key in row} - set(columns))
            for field in new:
                if field == "_row_id":
                    raise ValueError("reserved row field")
                self.connection.execute(f"ALTER TABLE {_identifier(name)} ADD COLUMN {_identifier(field)}")
                columns.append(field)
            query = (f"INSERT INTO {_identifier(name)} (" + ",".join(_identifier(key) for key in columns)
                     + ") VALUES (" + ",".join("?" for _ in columns) + ")")
            self.connection.executemany(query, [tuple(row.get(key) for key in columns) for row in batch])
            count += len(batch)
        return count

    def commit(self) -> None:
        self.connection.commit()

    def backup(self, destination: Path, **options) -> dict[str, object]:
        """Copy the complete SQLite database, preserving schema and scalar values.

        Read-only sources are supported. Commit or roll back a writable source
        first; SQLite backup cannot progress inside its own write transaction.
        """
        return backup_database(self.connection, self.path, destination, readonly=self.readonly, **options)

    def seal(self):
        """Explicitly checkpoint committed data while preserving journal mode."""
        if self.readonly:
            raise RuntimeError("row tables are read-only")
        return seal_connection(self.connection)

    def count(self, name: str) -> int:
        return int(self.connection.execute(f"SELECT COUNT(*) FROM {_identifier(name)}").fetchone()[0])

    def index(self, name: str, columns: Sequence[str]) -> None:
        if not set(columns).issubset(self.columns(name)):
            raise ValueError("index uses unknown columns")
        index = name + "__" + "_".join(columns)
        self.connection.execute(f"CREATE INDEX IF NOT EXISTS {_identifier(index)} ON {_identifier(name)} ("
                                + ",".join(_identifier(key) for key in columns) + ")")

    def rows(self, name: str, *, filters: Mapping[str, Any] | None = None,
             order_by: Sequence[str] = ()) -> Iterator[dict[str, Any]]:
        columns = self.columns(name)
        if not columns:
            return
        clauses, arguments = [], []
        for key, value in (filters or {}).items():
            if key not in columns:
                raise ValueError("filter uses unknown column: " + key)
            field = _identifier(key)
            values = value if isinstance(value, (tuple, list)) else (value,)
            nonnull = [item for item in values if item is not None]
            parts = []
            if nonnull:
                parts.append(field + " IN (" + ",".join("?" for _ in nonnull) + ")")
                arguments.extend(nonnull)
            if None in values:
                parts.append(field + " IS NULL")
            clauses.append("(" + " OR ".join(parts) + ")" if parts else "0")
        if not set(order_by).issubset(columns):
            raise ValueError("ordering uses unknown columns")
        query = "SELECT " + ",".join(_identifier(key) for key in columns) + " FROM " + _identifier(name)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY " + (",".join(_identifier(key) for key in order_by) if order_by else "_row_id")
        cursor = self.connection.execute(query, arguments)
        try:
            for row in cursor:
                yield dict(row)
        finally:
            # A suspended iterator can outlive its owner's context manager.
            if not self._closed:
                cursor.close()

    def export_csv(self, name: str, path: Path) -> int:
        """Write through a cursor; peak memory does not depend on table length."""
        fields, count = self.columns(name), 0
        with Path(path).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in self.rows(name):
                writer.writerow(row)
                count += 1
        return count


def _schema_type(values):
    available = [value for value in values if value is not None]
    if all(isinstance(value, (int,bool)) for value in available): return "INTEGER"
    if all(isinstance(value, (int,float,bool)) for value in available): return "REAL"
    if all(isinstance(value, str) for value in available): return "TEXT"
    raise TypeError("analysis tables support scalar integer, real and text columns")


def write_tables(path, tables):
    """One replaceable analysis database; CSV is an explicit export product."""
    with atomic_path(path) as temporary:
        connection = sqlite3.connect(temporary)
        try:
            with connection:
                for name, source in tables.items():
                    rows = list(source)
                    columns = list(dict.fromkeys(key for row in rows for key in row)) or ["status"]
                    definitions = ",".join(_identifier(column) + ' '+_schema_type(row.get(column) for row in rows) for column in columns)
                    connection.execute('CREATE TABLE ' + _identifier(name) + ' ('+definitions+') STRICT')
                    if rows:
                        insert = 'INSERT INTO ' + _identifier(name) + ' VALUES ('+','.join('?' for _ in columns)+')'
                        connection.executemany(insert, [tuple(row.get(column) for column in columns) for row in rows])
                connection.execute("PRAGMA user_version=1")
        finally:
            connection.close()
