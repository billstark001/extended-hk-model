"""Bounded SQLite row tables and streaming CSV exports for derived records."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
import csv
from itertools import islice
from pathlib import Path
import re
import sqlite3
from typing import Any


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
        try:
            self.connection.row_factory = sqlite3.Row
            actual = self.connection.execute("PRAGMA user_version").fetchone()[0]
            populated = self.connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1").fetchone()
            if actual != schema_version and (readonly or populated is not None):
                raise ValueError("derived row-table schema differs; use a new analysis directory")
            if not readonly:
                self.connection.execute(f"PRAGMA user_version={int(schema_version)}")
                self.connection.execute("PRAGMA temp_store=FILE")
        except BaseException:
            self.connection.close()
            raise
        self._columns: dict[str, list[str]] = {}

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        try:
            self.connection.commit() if kind is None else self.connection.rollback()
        finally:
            self.connection.close()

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
