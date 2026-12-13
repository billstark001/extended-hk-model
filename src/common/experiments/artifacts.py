"""Content-addressed derived artifacts; producers own their scientific dependencies."""

import json
import os
import shutil
import tempfile
import time
from copy import deepcopy
from pathlib import Path

from common.io.json import atomic_json, fingerprint, sha
from common.storage.documents import encode_document
from common.storage.tables import (
    ROW_DOCUMENT_CHUNKS,
    ROW_DOCUMENT_FORMAT,
    TABLE_CHUNK_ROWS,
    append_row_documents,
    empty_row_documents,
    iter_row_documents,
    row_documents_fingerprint,
    write_row_documents,
)


ARTIFACT_DOCUMENTS = "derived-artifacts-v1"


class ArtifactStage:
    """Typed derived tables and a summary in one experiment's document database."""

    def __init__(self, store, *, tables=None, summary=None):
        self.store = store
        self.tables = deepcopy(tables or {})
        self.summary = deepcopy(summary or {})
        self._pending = {}

    def write(self, name, rows):
        if not isinstance(name, str) or not name:
            raise ValueError("derived table names must be nonempty strings")
        self._pending.pop(name, None)
        self.tables[name] = write_row_documents(self.store, rows)
        return self.tables[name]["row_count"]

    def concatenate(self, name, sources):
        """Replace a table with ordered references to same-database source chunks.

        The source indexes must already belong to this experiment. No rows are
        decoded or rewritten here; readers and fingerprints authenticate the
        referenced chunks through the ordinary typed-table reader.
        """
        if not isinstance(name, str) or not name:
            raise ValueError("derived table names must be nonempty strings")
        sources = list(sources)
        if any(source.store.path != self.store.path for source in sources):
            raise ValueError("concatenated tables must share the same experiment database")
        result = empty_row_documents()
        for source in sources:
            source._flush_table(name)
            if name not in source.tables:
                raise FileNotFoundError("missing derived table: " + name)
            document = source.tables[name]
            columns, chunks, count = (document.get(key) for key in ("columns", "chunks", "row_count"))
            if (document.get("format") != ROW_DOCUMENT_FORMAT
                    or not isinstance(columns, list) or any(not isinstance(column, str) for column in columns)
                    or len(columns) != len(set(columns)) or not isinstance(chunks, list)
                    or any(not isinstance(chunk, str) or len(chunk) != 64
                           or any(character not in "0123456789abcdef" for character in chunk) for chunk in chunks)
                    or not isinstance(count, int) or isinstance(count, bool) or count < 0):
                raise ValueError("invalid concatenated typed table index")
            result["columns"].extend(column for column in columns if column not in result["columns"])
            result["chunks"].extend(chunks)
            result["row_count"] += count
        self._pending.pop(name, None)
        self.tables[name] = result
        return result["row_count"]

    def add(self, name, row):
        if not isinstance(name, str) or not name:
            raise ValueError("derived table names must be nonempty strings")
        pending = self._pending.setdefault(name, [])
        pending.append(dict(row))
        if len(pending) >= TABLE_CHUNK_ROWS:
            self._flush_table(name)

    def _flush_table(self, name):
        pending = self._pending.pop(name, [])
        if pending:
            self.tables[name] = append_row_documents(
                self.store, self.tables.get(name, empty_row_documents()), pending
            )

    def flush(self):
        for name in tuple(self._pending):
            self._flush_table(name)

    def names(self):
        self.flush()
        return list(self.tables)

    def rows(self, name):
        self._flush_table(name)
        if name not in self.tables:
            raise FileNotFoundError("missing derived table: " + name)
        yield from iter_row_documents(self.store, self.tables[name])

    def fingerprint(self, name):
        self._flush_table(name)
        if name not in self.tables:
            raise FileNotFoundError("missing derived table: " + name)
        return row_documents_fingerprint(self.store, self.tables[name])

    def fingerprints(self):
        return {name: self.fingerprint(name) for name in self.names()}

    def put_summary(self, value):
        if not isinstance(value, dict):
            raise TypeError("artifact summary must be a mapping")
        self.summary = deepcopy(value)

    def get_summary(self):
        return deepcopy(self.summary)

    def _index(self):
        self.flush()
        content = {"format": "table-set-v1", "tables": self.tables, "summary": self.summary}
        return {**content, "fingerprint": fingerprint(encode_document(content))}

    def publish(self, *, namespace="analysis-tables", key="tables"):
        self.store.put(namespace, key, self._index())

    @classmethod
    def _from_index(cls, store, index):
        content = {name: value for name, value in index.items() if name != "fingerprint"}
        if content.get("format") != "table-set-v1" or fingerprint(encode_document(content)) != index.get("fingerprint"):
            raise ValueError("derived table-set content/hash mismatch")
        if not isinstance(index["tables"], dict) or not isinstance(index["summary"], dict):
            raise ValueError("derived tables and summary must be mappings")
        stage = cls(store, tables=index["tables"], summary=index["summary"])
        stage.fingerprints()
        return stage

    @classmethod
    def load(cls, store, *, namespace="analysis-tables", key="tables"):
        index = store.get(namespace, key)
        if index is None:
            raise FileNotFoundError(f"missing derived table-set: {namespace}/{key}")
        return cls._from_index(store, index)


class DBArtifactCache:
    """Content-addressed derived artifacts without per-configuration disk files."""

    def __init__(self, store, *, force=False):
        self.store, self.force = store, force
        self.hits = self.computed = self.imported = 0

    def materialize(self, name, dependencies, producer):
        key = fingerprint(dependencies)
        identifier = name + "/" + key
        if not self.force:
            try:
                saved = self.store.get(ARTIFACT_DOCUMENTS, identifier)
                if (saved is not None and saved["schema"] == 1 and saved["name"] == name and saved["key"] == key
                        and fingerprint(saved["dependencies"]) == key):
                    stage = ArtifactStage._from_index(self.store, saved["stage"])
                    self.hits += 1
                    return stage
            except (ValueError, KeyError, TypeError):
                pass  # Derived caches are recomputed; original observations stay untouched.
        stage = ArtifactStage(self.store)
        producer(stage)
        index = stage._index()
        self.store.put(ARTIFACT_DOCUMENTS, identifier, {
            "schema": 1, "name": name, "key": key,
            "dependencies": dependencies, "stage": index,
        })
        self.computed += 1
        return stage

    def import_from(self, other_store):
        """Copy only validated cache indexes and their typed chunks from another experiment.

        Observations, final analysis indexes and unrelated document namespaces are
        never imported. Raw encoded bodies keep all document types and hashes.
        """
        if other_store.path == self.store.path:
            return 0
        copied_chunks: set[str] = set()
        imported = 0
        source = other_store.connection
        destination = self.store.connection
        for key, body in source.execute(
            "SELECT key,body FROM documents WHERE namespace=? ORDER BY key", (ARTIFACT_DOCUMENTS,)
        ):
            try:
                index = json.loads(body)
                if (index["schema"] != 1 or key != index["name"] + "/" + index["key"]
                        or fingerprint(index["dependencies"]) != index["key"]):
                    continue
                stage = index["stage"]
                content = {name: value for name, value in stage.items() if name != "fingerprint"}
                if content["format"] != "table-set-v1" or fingerprint(content) != stage["fingerprint"]:
                    continue
                chunks = {digest for table in stage["tables"].values() for digest in table["chunks"]}
                # Validate first; an invalid artifact publishes neither its index nor chunks.
                for digest in chunks:
                    row = source.execute("SELECT body FROM documents WHERE namespace=? AND key=?",
                                         (ROW_DOCUMENT_CHUNKS, digest)).fetchone()
                    if row is None or fingerprint(json.loads(row[0])) != digest:
                        raise ValueError("missing or changed imported cache chunk")
                # Structural row/index checks use bounded typed chunk decoding.
                ArtifactStage._from_index(other_store, other_store.get(ARTIFACT_DOCUMENTS, key)["stage"])
            except (ValueError, KeyError, TypeError):
                continue
            with destination:
                for digest in chunks - copied_chunks:
                    chunk_body = source.execute("SELECT body FROM documents WHERE namespace=? AND key=?",
                                                (ROW_DOCUMENT_CHUNKS, digest)).fetchone()[0]
                    destination.execute(
                        "INSERT INTO documents(namespace,key,body,updated_ns) VALUES(?,?,?,?) "
                        "ON CONFLICT(namespace,key) DO UPDATE SET body=excluded.body,updated_ns=excluded.updated_ns",
                        (ROW_DOCUMENT_CHUNKS, digest, chunk_body, time.time_ns()),
                    )
                destination.execute(
                    "INSERT INTO documents(namespace,key,body,updated_ns) VALUES(?,?,?,?) "
                    "ON CONFLICT(namespace,key) DO UPDATE SET body=excluded.body,updated_ns=excluded.updated_ns",
                    (ARTIFACT_DOCUMENTS, key, body, time.time_ns()),
                )
            copied_chunks.update(chunks)
            imported += 1
        self.imported += imported
        return imported


class ArtifactCache:
    def __init__(self, root, *, force=False):
        self.root, self.force = Path(root), force
        self.hits = self.computed = 0

    def materialize(self, name, dependencies, producer):
        key = fingerprint(dependencies)
        target = self.root / name / key
        marker = target / "artifact.json"
        if not self.force and marker.is_file():
            try:
                saved = json.loads(marker.read_text())
                valid = saved.get("key") == key and all(
                    (target / f).resolve().is_relative_to(target.resolve())
                    and (target / f).is_file()
                    and sha(target / f) == h
                    for f, h in saved["files"].items()
                )
            except (OSError, ValueError, KeyError, TypeError):
                valid = False
            if valid:
                self.hits += 1
                return target
        target.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".artifact-", dir=target.parent))
        try:
            producer(stage)
            atomic_json(
                stage / "artifact.json",
                {
                    "key": key,
                    "dependencies": dependencies,
                    "files": {str(p.relative_to(stage)): sha(p) for p in sorted(stage.rglob("*")) if p.is_file()},
                },
            )
            if target.exists():
                shutil.rmtree(target)
            os.replace(stage, target)
            self.computed += 1
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        return target
