"""Explicitly reviewed transport-source compatibility, independent of mounts.

This adapter never treats an arbitrary source change as equivalent. A caller
must supply exact old/new hashes for each reviewed I/O-only source transition.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from common.io.json import fingerprint
from ehk.domain import to_wire


def source_key(value):
    text = str(value).replace("\\", "/")
    if text.startswith(("model/", "smp/")):
        return text
    for marker, prefix in (("/smp_bindings/", "smp/smp_bindings/"),
                           ("/experiments/", "model/experiments/"),
                           ("/src/", "model/src/")):
        if marker in text:
            return prefix + text.split(marker, 1)[1]
    raise ValueError(f"source key has no declared repository base: {value}")


def compatible_sources(recorded, current):
    """Validate all scientific settings and each source hash; return receipt SHA."""
    old, new = to_wire(recorded), to_wire(current)
    old_code = dict(old.pop("source_sha256"))
    new_code = dict(new.pop("source_sha256"))
    collector = "model/experiments/paper/validation/pathway_metrics/alignment/raw.py"
    old_code[collector] = old.pop("collector_sha256")
    new_code[collector] = new.pop("collector_sha256")
    if old != new:
        raise ValueError("current metric/reader sources differ from the frozen baseline")
    return compatible_source_hashes(old_code, new_code)


def compatible_source_hashes(recorded, current):
    """Compare an exact declared source set using repository-relative names."""
    old = {source_key(k): v for k, v in recorded.items()}
    new = {source_key(k): v for k, v in current.items()}
    if len(old) != len(recorded) or len(new) != len(current):
        raise ValueError("ambiguous repository-relative source identities")
    changes = {(key, old[key], new[key]) for key in old.keys() & new.keys() if old[key] != new[key]}
    if old.keys() != new.keys():
        # Inventoried wrapper additions/removals require a complete reviewed
        # source graph, not a wildcard exemption or a guessed old file hash.
        receipt_sha256 = reviewed_source_set(old, new)
        if changes:
            # Graph approval must not silently approve changes to shared code.
            if reviewed_source_changes(changes) != receipt_sha256:
                raise ValueError("reviewed source compatibility receipt changed during validation")
        return receipt_sha256
    return reviewed_source_changes(changes)


def compatible_source(key, recorded, current):
    """Authenticate one exact reviewed transport transition, preserving its identity."""
    return reviewed_source_changes(set() if recorded == current else {(source_key(key), recorded, current)})


def reviewed_source_changes(changed):
    if not changed:
        return None
    document, receipt_sha256 = compatibility_document()
    allowed = set()
    for row in document["sources"]:
        key = row.get("repository_id", "") + "/" + row.get("path", "")
        old_hash, new_hash = row.get("old_sha256", ""), row.get("new_sha256", "")
        if (row.get("reason") != "transport-only" or not re.fullmatch(r"[a-f0-9]{64}", old_hash)
                or not re.fullmatch(r"[a-f0-9]{64}", new_hash) or source_key(key) != key):
            raise ValueError("invalid reviewed source compatibility entry")
        allowed.add((key, old_hash, new_hash))
    if not changed <= allowed:
        raise ValueError("unreviewed metric/reader source change in frozen baseline")
    return receipt_sha256


def compatibility_document():
    """Read and authenticate the exact receipt bytes used for this decision."""
    receipt = os.environ.get("EHK_SOURCE_COMPATIBILITY")
    if not receipt:
        raise ValueError("current metric/reader sources differ from the frozen baseline; explicit reviewed source compatibility is required")
    data = Path(receipt).expanduser().resolve().read_bytes()
    document = json.loads(data.decode("utf-8-sig"))
    if (not isinstance(document, dict) or type(document.get("schema")) is not int or document["schema"] != 1
            or not isinstance(document.get("sources"), list)
            or not isinstance(document.get("source_sets", []), list)):
        raise ValueError("unsupported reviewed source compatibility schema")
    return document, hashlib.sha256(data).hexdigest()


def _declared_source_set(value):
    if not isinstance(value, dict):
        raise ValueError("reviewed source set must be a complete source map")
    for key, digest in value.items():
        if (not isinstance(key, str) or source_key(key) != key or not isinstance(digest, str)
                or not re.fullmatch(r"[a-f0-9]{64}", digest)):
            raise ValueError("invalid reviewed source set entry")
    return value


def reviewed_source_set(old, new):
    """Allow only a registered exact old/new graph transition for I/O wrappers."""
    document, receipt_sha256 = compatibility_document()
    allowed = False
    for row in document.get("source_sets", []):
        if not isinstance(row, dict) or row.get("reason") != "transport-only":
            raise ValueError("invalid reviewed source set metadata")
        before = _declared_source_set(row.get("old"))
        after = _declared_source_set(row.get("new"))
        if (row.get("old_fingerprint") != fingerprint(before)
                or row.get("new_fingerprint") != fingerprint(after)):
            raise ValueError("reviewed source set fingerprint differs from its declared map")
        allowed |= before == old and after == new
    if not allowed:
        raise ValueError("unreviewed source set addition or removal in frozen baseline")
    return receipt_sha256
