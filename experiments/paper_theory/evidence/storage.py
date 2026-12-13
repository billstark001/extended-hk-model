"""Lossless SQLite observation documents shared with the EHK storage layer."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from common.io.json import fingerprint
from common.runtime.failures import ProtocolError
from common.storage.documents import DocumentStore, decode_document, encode_document

DATABASE = "experiment.sqlite"
OBS_NAMESPACE = "theory-observations-v1"


def is_reference(value):
    return isinstance(value, dict) and "document" in value and "sha256" in value


def document_references(value):
    """Yield references without interpreting task metadata or numerical values."""
    if is_reference(value):
        yield {"document": value["document"], "sha256": value["sha256"]}
    elif isinstance(value, dict):
        for member in value.values():
            yield from document_references(member)
    elif isinstance(value, (list, tuple)):
        for member in value:
            yield from document_references(member)


def reference_key(reference):
    if not is_reference(reference):
        raise ProtocolError("observation resource is not a document reference")
    key = reference["document"]
    if (not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key)
            or reference["sha256"] != key):
        raise ProtocolError("observation document reference/hash mismatch")
    return key


class ObservationStore:
    """Authenticated content-addressed documents in one experiment database."""

    def __init__(self, path, *, readonly=False):
        self.path = Path(path).resolve()
        self.readonly = readonly
        self.documents = DocumentStore(self.path, readonly=readonly)
        self._written = set()

    @property
    def connection(self):
        return self.documents.connection

    @property
    def digests(self):
        return {key: key for (key,) in self.connection.execute(
            "SELECT key FROM documents WHERE namespace=?", (OBS_NAMESPACE,))}

    @staticmethod
    def references(value):
        return document_references(value)

    def put(self, value):
        # Encoding once avoids repeatedly compressing large arrays. Passing the
        # encoded value through DocumentStore preserves its canonical wire form.
        encoded = encode_document(value)
        digest = fingerprint(encoded)
        if digest not in self._written:
            self.documents.put(OBS_NAMESPACE, digest, encoded)
            self._written.add(digest)
        return {"document": digest, "sha256": digest}

    def body(self, reference):
        key = reference_key(reference)
        row = self.connection.execute(
            "SELECT body FROM documents WHERE namespace=? AND key=?", (OBS_NAMESPACE, key)).fetchone()
        if row is None:
            raise ProtocolError(f"missing observation document: {key}")
        body = row[0]
        if not isinstance(body, str) or hashlib.sha256(body.encode("utf-8")).hexdigest() != key:
            raise ProtocolError(f"observation document content changed: {key}")
        return body

    def get(self, reference):
        return decode_document(json.loads(self.body(reference)))

    def copy_from(self, source, references):
        """Copy authenticated encoded values without decoding NumPy arrays."""
        if self.readonly:
            raise RuntimeError("observation store is read-only")
        pending = []
        pending_keys = set()
        for reference in references:
            key = reference_key(reference)
            # Every selected source is authenticated, including a duplicate
            # document already copied from another producer/database.
            body = source.body(reference)
            if key in self._written or key in pending_keys:
                continue
            pending.append((OBS_NAMESPACE, key, body, time.time_ns()))
            pending_keys.add(key)
            if len(pending) == 32:
                self._copy_rows(pending)
                self._written.update(pending_keys)
                pending.clear()
                pending_keys.clear()
        if pending:
            self._copy_rows(pending)
            self._written.update(pending_keys)

    def _copy_rows(self, rows):
        with self.connection:
            self.connection.executemany(
                "INSERT INTO documents(namespace,key,body,updated_ns) VALUES(?,?,?,?) "
                "ON CONFLICT(namespace,key) DO UPDATE SET body=excluded.body,updated_ns=excluded.updated_ns", rows)

    def close(self):
        self.documents.close()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        return self.documents.__exit__(kind, value, traceback)


def write_series(store, columns):
    """Keep scalar series in their original typed arrays, with no decimal conversion."""
    return store.put({name: np.asarray(value) for name, value in columns.items()})


def write_matrices(store, arrays, bins=None):
    return {name: {**store.put(np.asarray(value)), "shape": list(np.asarray(value).shape)}
            for name, value in arrays.items()}


def write_structured(store, arrays):
    info = {}
    for name, value in arrays.items():
        value = np.asarray(value)
        if value.ndim != 1 or value.dtype.kind not in ("U", "S"):
            raise ProtocolError("structured snapshot must be a one-dimensional JSON string vector")
        info[name] = {**store.put(value), "shape": list(value.shape), "encoding": "json"}
    return info


def _scalar_values(values):
    """Pack homogeneous scalars only when their values and semantic types survive."""
    scalars = [value.item() if isinstance(value, np.generic) or
               isinstance(value, np.ndarray) and value.ndim == 0 else value for value in values]
    kinds = {type(value) for value in scalars}
    if len(kinds) != 1:
        return scalars
    kind = next(iter(kinds))
    if kind is bool:
        return np.asarray(scalars, dtype=np.bool_)
    if kind is int:
        low, high = min(scalars), max(scalars)
        if -(2**63) <= low and high < 2**63:
            return np.asarray(scalars, dtype=np.int64)
        if 0 <= low and high < 2**64:
            return np.asarray(scalars, dtype=np.uint64)
        return scalars
    if kind is float:
        return np.asarray(scalars, dtype=np.float64)
    # Text/missing/structured scalar values retain their exact Python form.
    return scalars


def write_frames(store, frames, alpha=None, bins=None):
    """Separate compressed scalar columns from sparse snapshot array fields."""
    keys = sorted({name for frame in frames for name, value in frame.items() if np.asarray(value).ndim == 0})
    columns = {}
    for name in keys:
        indices = [index for index, frame in enumerate(frames) if name in frame]
        values = [frames[index][name] for index in indices]
        column = {"values": _scalar_values(values)}
        if len(indices) != len(frames):
            column["indices"] = np.asarray(indices, dtype=np.int64)
        columns[name] = column
    series = store.put({"format": "frames-v1", "length": len(frames), "columns": columns})
    arrays: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for index, frame in enumerate(frames):
        for name, value in frame.items():
            value = np.asarray(value)
            if value.ndim and value.size:
                arrays[name][str(index)] = value
    return {"series": series, "arrays": {
        name: {**store.put(values), "shapes": {index: list(value.shape) for index, value in values.items()}}
        for name, values in arrays.items()
    }}
