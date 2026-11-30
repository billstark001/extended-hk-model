"""Canonical hashes and atomic JSON/gzip storage."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from dataclasses import fields, is_dataclass
from pathlib import Path

from common.io.atomic import atomic_path


def json_default(value):
    """Encode explicit records only at a JSON serialization boundary."""
    if hasattr(value, "__wire__"):
        return value.__wire__(preserve_arrays=False)
    if hasattr(value, "__json__"):
        return value.__json__()
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"unsupported JSON value: {type(value).__name__}")


def canonical(value):
    """Serialize JSON with sorted keys and compact separators; reject NaN and infinities."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=json_default)


def fingerprint(value):
    """Return the SHA256 of canonical JSON so identities do not depend on mapping insertion order."""
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    """Hash large records with bounded memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_json(data, origin='JSON input'):
    """Decode strict JSON, rejecting the nonstandard NaN/Infinity constants."""
    def invalid(value):
        raise ValueError(f'Nonfinite JSON constant {value} in {origin}')
    return json.loads(data, parse_constant=invalid)


def read_json(path):
    return decode_json(Path(path).read_bytes(), str(path))


def atomic_json(path, value, *, compact=False):
    """Create parents and replace a JSON file atomically after flushing its temporary file; reject nonfinite values."""
    options = (dict(ensure_ascii=False, separators=(',', ':')) if compact
               else dict(indent=2, sort_keys=True))
    with atomic_path(path) as temporary:
        with temporary.open('w', encoding='utf-8') as f:
            f.write(json.dumps(value, **options, allow_nan=False, default=json_default) + "\n")
            f.flush()
            os.fsync(f.fileno())


def save_result(path, value):
    """Create parents and atomically replace a gzip record containing canonical JSON."""
    with atomic_path(path) as temporary:
        with gzip.open(temporary, "wt") as f:
            f.write(canonical(value))


def read_result(path):
    """Load one gzip-compressed JSON record; propagate decompression and JSON errors."""
    with gzip.open(path, "rt") as f:
        return json.load(f)
