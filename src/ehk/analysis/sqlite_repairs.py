"""Explicit, content-bound compatibility for sealed SQLite container repairs.

An operator must opt into a reviewed receipt catalog. Its paths are relative to
the catalog and data root, so moving the archive does not invalidate the proof.
This is not permission to ignore an arbitrary WAL or a subsequently edited DB.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path, PurePosixPath

from ehk.domain import FileIdentity


def _relative(value):
    if not isinstance(value, str) or "\\" in value or ":" in value:
        raise ValueError("SQLite repair paths must be relative POSIX paths")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in (".", "..") for part in path.parts):
        raise ValueError("invalid SQLite repair member path")
    if path.as_posix() != value:
        raise ValueError("noncanonical SQLite repair member path")
    return path


def _descriptor(value, *, before=False):
    if (not isinstance(value, dict) or type(value.get("size")) is not int or value["size"] < 0
            or not isinstance(value.get("sha256"), str)
            or re.fullmatch(r"[a-f0-9]{64}", value["sha256"]) is None
            or (before and type(value.get("mtime_ns")) is not int)):
        raise ValueError("invalid SQLite repair file descriptor")


@lru_cache(maxsize=4)
def _read_catalog(filename, size, mtime_ns):
    # The explicit catalog is trusted evidence; the raw main/WAL are rehashed on
    # every use. Stat-keyed caching avoids parsing a large catalog per trajectory.
    path = Path(filename)
    catalog = json.loads(path.read_text(encoding="utf-8-sig"))
    if (not isinstance(catalog, dict) or catalog.get("schema") != "ehk-sqlite-repair-catalog/v1"
            or not isinstance(catalog.get("repairs"), list)):
        raise ValueError("unsupported SQLite repair receipt catalog")
    root_value = catalog.get("root")
    if (not isinstance(root_value, str) or "\\" in root_value or ":" in root_value
            or PurePosixPath(root_value).is_absolute()):
        raise ValueError("SQLite repair catalog root must be owner-relative")
    root = (path.parent / root_value).resolve()
    by_directory = {}
    seen = set()
    for repair in catalog["repairs"]:
        if not isinstance(repair, dict):
            raise ValueError("invalid SQLite repair entry")
        member = _relative(repair.get("database"))
        # Index declared paths lexically. Resolving every member here performs
        # thousands of unrelated filesystem lookups in each analysis worker.
        # The selected database is checked against the real filesystem below.
        target = root.joinpath(*member.parts)
        if not target.is_relative_to(root) or target in seen:
            raise ValueError("duplicate or escaping SQLite repair database")
        seen.add(target)
        for phase in ("before", "after"):
            values = repair.get(phase, {})
            for name in ("main", "wal"):
                _descriptor(values.get(name), before=phase == "before")
        proof = repair.get("proof", {})
        if (proof.get("main_alone_matches") is not True or proof.get("retained_wal_matches") is not True
                or proof.get("integrity_check") != "ok" or proof.get("foreign_key_check") != []
                or not isinstance(proof.get("logical_sha256"), str)
                or re.fullmatch(r"[a-f0-9]{64}", proof["logical_sha256"]) is None):
            raise ValueError("SQLite repair receipt lacks a complete logical-content proof")
        if any(repair["before"]["wal"][key] != repair["after"]["wal"][key] for key in ("size", "sha256")):
            raise ValueError("SQLite repair receipt does not preserve the original WAL")
        by_directory.setdefault(target.parent, {})[target.name] = repair
    return root, by_directory


def configured_repairs(directory):
    """Return only explicitly trusted repairs directly belonging to this run."""
    filename = os.environ.get("EHK_SQLITE_REPAIR_RECEIPTS")
    if not filename:
        return {}
    path = Path(filename).expanduser().resolve()
    info = path.stat()
    root, by_directory = _read_catalog(str(path), info.st_size, info.st_mtime_ns)
    requested = Path(os.path.abspath(directory))
    resolved = requested.resolve()
    owner = requested if requested in by_directory else resolved
    repairs = by_directory.get(owner, {})
    for name in repairs:
        target = owner / name
        actual = target.resolve()
        if not actual.is_relative_to(root) or actual != target:
            raise ValueError("SQLite repair database aliases or escapes its declared root")
    return repairs


def matches(item: FileIdentity, descriptor) -> bool:
    """Bind a current hash or an archived legacy size/timestamp descriptor."""
    return item.size == descriptor["size"] and (
        item.sha256 == descriptor["sha256"] if item.sha256 is not None
        else item.mtime_ns == descriptor.get("mtime_ns"))


def normalize_repaired_files(directory, files):
    """Ignore a proven redundant WAL only while its DB and WAL still match."""
    by_name = {item.path: item for item in files}
    excluded = set()
    for name, repair in configured_repairs(directory).items():
        main = by_name.get(name)
        if main is None or not matches(main, repair["after"]["main"]):
            raise ValueError(f"repaired SQLite main changed: {name}")
        wal = by_name.get(name + "-wal")
        if wal is not None and not matches(wal, repair["after"]["wal"]):
            raise ValueError(f"repaired SQLite WAL changed: {name}-wal")
        excluded.add(name + "-wal")
    return [item for item in files if item.path not in excluded]


def authenticated_replacements(directory, before):
    """Find exact old container descriptors eligible for the recorded repair."""
    replacements = {}
    for name, repair in configured_repairs(directory).items():
        original = before.get(name)
        if original is None:
            continue
        if matches(original, repair["before"]["main"]):
            wal = before.get(name + "-wal")
            if wal is None and matches(original, repair["after"]["main"]):
                replacements[name] = repair
                continue
            if wal is None or not matches(wal, repair["before"]["wal"]):
                raise ValueError(f"SQLite repair does not authenticate the original WAL: {name}")
            replacements[name] = repair
        elif matches(original, repair["after"]["main"]):
            # A new identity omits the redundant WAL; an older post-checkpoint
            # identity may still include the retained original WAL.
            wal = before.get(name + "-wal")
            if wal is not None and not matches(wal, repair["after"]["wal"]):
                raise ValueError(f"SQLite repair does not authenticate the recorded WAL: {name}")
            replacements[name] = repair
    return replacements
