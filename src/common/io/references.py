"""Portable artifact references and explicit, read-only legacy relocation.

Locations never supply scientific identity. Callers must keep their existing
content, producer and protocol checks after resolving a reference. In particular,
an explicit legacy map wins over an old location that still happens to exist.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

from common.io.json import sha

CATALOG_SCHEMA = "ehk-catalog/v2"


@lru_cache(maxsize=8)
def _json_snapshot(path: str, size: int, modified_ns: int):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _read_json(path: Path):
    info = path.stat()
    return _json_snapshot(str(path), info.st_size, info.st_mtime_ns)


def _absolute(value: str) -> bool:
    return value.startswith(("/", "\\\\")) or bool(re.match(r"^[A-Za-z]:[\\/]", value))


def _mount(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    if _absolute(value) and not path.is_absolute():
        raise ValueError(f"foreign absolute mount requires a native location: {value}")
    return (path if path.is_absolute() else base / path).resolve()


def _parts(value: str) -> tuple[str, ...]:
    # PureWindowsPath also understands drive paths on Linux. Do not interpret an
    # old Windows drive as a relative POSIX filename or search for its basename.
    if re.match(r"^[A-Za-z]:[\\/]", value) or value.startswith("\\\\"):
        return tuple(part.casefold() for part in PureWindowsPath(value).parts)
    return PurePosixPath(value.replace("\\", "/")).parts


def _relative(value: str, *, allow_parent: bool = False) -> str:
    if not isinstance(value, str) or not value or _absolute(value) or "\\" in value:
        raise ValueError("reference path must be nonempty POSIX relative text")
    path = PurePosixPath(value)
    if not allow_parent and ".." in path.parts:
        raise ValueError("reference path escapes its declared root")
    return path.as_posix()


@dataclass(frozen=True, slots=True, kw_only=True)
class ResourceRef:
    """A typed reference for new manifests; legacy string fields remain readable."""

    scope: Literal["manifest", "dataset", "repository"]
    path: str
    dataset_id: str | None = None
    repository_id: str | None = None
    sha256: str | None = None
    bytes: int | None = None

    def __post_init__(self):
        _relative(self.path)
        if self.scope not in ("manifest", "dataset", "repository"):
            raise ValueError("unknown reference scope")
        if (self.scope == "dataset") != (self.dataset_id is not None):
            raise ValueError("dataset scope requires exactly one dataset identity")
        if (self.scope == "repository") != (self.repository_id is not None):
            raise ValueError("repository scope requires exactly one repository identity")
        if self.sha256 is not None and not re.fullmatch(r"[a-f0-9]{64}", self.sha256):
            raise ValueError("invalid reference SHA256")
        if self.bytes is not None and (type(self.bytes) is not int or self.bytes < 0):
            raise ValueError("invalid reference byte count")


class ReferenceResolver:
    """Resolve catalog refs and explicit old-root mappings without mutating inputs."""

    def __init__(self, *, catalog: str | Path | None = None, path_map: str | Path | None = None):
        catalog = catalog if catalog is not None else os.environ.get("EHK_CATALOG")
        path_map = path_map if path_map is not None else os.environ.get("EHK_PATH_MAP")
        self.catalog_path = Path(catalog).expanduser().resolve() if catalog else None
        self.map_path = Path(path_map).expanduser().resolve() if path_map else None
        self.catalog: dict[str, Any] = {}
        self.roots: list[tuple[tuple[str, ...], str, Path]] = []
        if self.catalog_path is not None:
            self.catalog = _read_json(self.catalog_path)
            if self.catalog.get("schema") != CATALOG_SCHEMA:
                raise ValueError("unsupported dataset catalog schema")
            if not isinstance(self.catalog.get("datasets"), dict):
                raise ValueError("catalog datasets must be a mapping")
            for entry in self.catalog["datasets"].values():
                self._catalog_root(entry)
        if self.map_path is not None:
            mapping = _read_json(self.map_path)
            if mapping.get("schema") != 1 or not isinstance(mapping.get("roots"), list):
                raise ValueError("unsupported legacy path-map schema")
            seen = set()
            for row in mapping["roots"]:
                old, new = row.get("from"), row.get("to")
                if not isinstance(old, str) or not _absolute(old) or not isinstance(new, str) or not new:
                    raise ValueError("path-map entries require an absolute from and a nonempty to")
                parts = _parts(old)
                if parts in seen:
                    raise ValueError("duplicate legacy path-map root")
                seen.add(parts)
                self.roots.append((parts, old, _mount(new, self.map_path.parent)))
            self.roots.sort(key=lambda row: len(row[0]), reverse=True)

    def _catalog_root(self, entry: Mapping[str, Any]) -> Path:
        if self.catalog_path is None or not isinstance(entry, Mapping):
            raise ValueError("invalid catalog entry")
        anchor = self.catalog_path.parent
        if entry.get("mount") is not None:
            mount = self.catalog.get("mounts", {}).get(entry["mount"])
            if not isinstance(mount, str) or not mount:
                raise ValueError("dataset uses an unregistered external mount")
            anchor = _mount(mount, self.catalog_path.parent)
        relative = _relative(entry.get("root", "."))
        root = (anchor / relative).resolve()
        if not root.is_relative_to(anchor):
            raise ValueError("catalog location escapes its declared root")
        return root

    def remap(self, value: str) -> Path | None:
        parts = _parts(value)
        for old, original, target in self.roots:
            if parts[:len(old)] == old:
                # Keep suffix case/spelling, even though Windows prefixes compare
                # case-insensitively. Components, not string prefixes, match.
                suffix = (PureWindowsPath(value).parts if re.match(r"^[A-Za-z]:[\\/]", value)
                          or value.startswith("\\\\") else PurePosixPath(value.replace("\\", "/")).parts)
                result = target.joinpath(*suffix[len(old):]).resolve()
                if not result.is_relative_to(target):
                    raise ValueError(f"legacy path escapes mapped root: {original}")
                return result
        return None

    def _dataset(self, identifier: str) -> Path:
        aliases = self.catalog.get("aliases", {})
        identifier = aliases.get(identifier, identifier)
        entry = self.catalog.get("datasets", {}).get(identifier)
        if entry is None:
            raise ValueError(f"dataset is not registered in EHK_CATALOG: {identifier}")
        return self._catalog_root(entry)

    def _dataset_file(self, identifier: str, relative: str) -> Mapping[str, Any]:
        identifier = self.catalog.get("aliases", {}).get(identifier, identifier)
        entry = self.catalog.get("datasets", {}).get(identifier)
        if entry is None or entry.get("manifest") is None:
            return {}
        root = self._dataset(identifier)
        manifest_path = (root / _relative(entry["manifest"])).resolve()
        if not manifest_path.is_relative_to(root):
            raise ValueError("dataset manifest escapes its root")
        manifest = _read_json(manifest_path)
        if manifest.get("schema") != "ehk-dataset/v2" or manifest.get("dataset_id") != identifier:
            raise ValueError("dataset manifest identity differs from its catalog")
        files = manifest.get("files", {})
        item = files.get(relative)
        if item is None:
            if (root / relative).is_dir():
                return {}
            raise ValueError(f"file is not an authenticated member of dataset {identifier}: {relative}")
        return {"sha256": item} if isinstance(item, str) else item

    def _repository(self, identifier: str) -> Path:
        entry = self.catalog.get("repositories", {}).get(identifier)
        if entry is None:
            raise ValueError(f"repository is not registered: {identifier}")
        raw = entry["root"] if isinstance(entry, Mapping) else entry
        root = _mount(raw, self.catalog_path.parent)
        return self.remap(str(root)) or root

    def resolve(self, value: ResourceRef | Mapping[str, Any] | str | Path, *, base: str | Path,
                expected_sha256: str | None = None) -> Path:
        base = Path(base).expanduser().resolve()
        if isinstance(value, Mapping):
            value = ResourceRef(**value)
        expected_bytes = None
        if isinstance(value, ResourceRef):
            if expected_sha256 is not None and value.sha256 not in (None, expected_sha256):
                raise ValueError("reference and caller disagree on expected SHA256")
            expected_sha256 = expected_sha256 or value.sha256
            expected_bytes = value.bytes
            if value.scope == "manifest":
                root = base
            elif value.scope == "dataset":
                root = self._dataset(value.dataset_id)
                item = self._dataset_file(value.dataset_id, value.path)
                if expected_sha256 is not None and item.get("sha256") not in (None, expected_sha256):
                    raise ValueError("reference and dataset manifest disagree on SHA256")
                expected_sha256 = expected_sha256 or item.get("sha256")
                if expected_bytes is not None and item.get("bytes") not in (None, expected_bytes):
                    raise ValueError("reference and dataset manifest disagree on byte count")
                expected_bytes = expected_bytes if expected_bytes is not None else item.get("bytes")
            else:
                root = self._repository(value.repository_id)
            result = (root / value.path).resolve()
            if not result.is_relative_to(root):
                raise ValueError("reference escapes its declared root")
        else:
            text = str(value)
            if text.startswith(("dataset:", "repository:")):
                # argparse Path values on Windows normalize URI separators.
                text = text.replace("\\", "/")
            if text.startswith("repository:"):
                identifier, _, relative = text[len("repository:"):].lstrip("/").partition("/")
                root = self._repository(identifier)
                result = (root / _relative(relative or ".")).resolve()
                if not result.is_relative_to(root):
                    raise ValueError("repository reference escapes its root")
            elif text.startswith("dataset:"):
                identifier, sep, relative = text[len("dataset:"):].lstrip("/").partition("/")
                if not identifier:
                    raise ValueError("dataset reference lacks an identity")
                root = self._dataset(identifier)
                relative = _relative(relative or ".")
                item = self._dataset_file(identifier, relative)
                if expected_sha256 is not None and item.get("sha256") not in (None, expected_sha256):
                    raise ValueError("caller and dataset manifest disagree on SHA256")
                expected_sha256 = expected_sha256 or item.get("sha256")
                expected_bytes = item.get("bytes")
                result = (root / relative).resolve()
                if not result.is_relative_to(root):
                    raise ValueError("dataset reference escapes its root")
            elif _absolute(text):
                result = self.remap(text)
                if result is None:
                    result = Path(text).expanduser()
                    if not result.is_absolute():
                        raise ValueError(f"foreign absolute path needs EHK_PATH_MAP: {text}")
                    result = result.resolve()
            else:
                # Legacy string schemas explicitly use their owning manifest's
                # directory. Parent components are allowed for existing sibling
                # layouts, never interpreted relative to process cwd.
                result = (base / text.replace("\\", "/")).resolve()
        if expected_bytes is not None and result.stat().st_size != expected_bytes:
            raise ValueError(f"reference byte count differs: {result}")
        if expected_sha256 is not None and sha(result) != expected_sha256:
            raise ValueError(f"reference SHA256 differs: {result}")
        return result

    def portable(self, value: str | Path, *, base: str | Path) -> str:
        path = Path(value).expanduser().resolve()
        matches = []
        for identifier, entry in self.catalog.get("datasets", {}).items():
            root = self._catalog_root(entry)
            if path.is_relative_to(root):
                matches.append((len(root.parts), identifier, root))
        if matches:
            _, identifier, root = max(matches)
            return f"dataset:{identifier}/{path.relative_to(root).as_posix()}"
        for identifier in self.catalog.get("repositories", {}):
            root = self._repository(identifier)
            if path.is_relative_to(root):
                return f"repository:{identifier}/{path.relative_to(root).as_posix()}"
        try:
            return Path(os.path.relpath(path, Path(base).expanduser().resolve())).as_posix()
        except ValueError as error:
            raise ValueError("cross-drive references require an explicit EHK_CATALOG dataset") from error


def resolve_path(value, *, base, expected_sha256=None) -> Path:
    return ReferenceResolver().resolve(value, base=base, expected_sha256=expected_sha256)


def portable_path(value, *, base) -> str:
    return ReferenceResolver().portable(value, base=base)


def has_path_mapping(value) -> bool:
    return _absolute(str(value)) and ReferenceResolver().remap(str(value)) is not None


def source_hashes(paths: Sequence[str | Path], *, root: str | Path) -> dict[str, str]:
    """Hash source files with repository-relative keys, independent of checkout."""
    root = Path(root).resolve()
    return {Path(path).resolve().relative_to(root).as_posix(): sha(path) for path in paths}
