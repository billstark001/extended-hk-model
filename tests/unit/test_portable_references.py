import json
import os
import shutil
from pathlib import PureWindowsPath

import pytest

from common.io.json import sha
from common.io.references import ReferenceResolver, ResourceRef, portable_path, resolve_path, source_hashes


def test_catalog_moves_without_changing_references_and_rejects_changed_content(tmp_path, monkeypatch):
    original = tmp_path / "old"
    (original / "study/raw").mkdir(parents=True)
    payload = original / "study/raw/input.txt"
    payload.write_text("authenticated observation")
    catalog = {"schema": "ehk-catalog/v2", "datasets": {"observations-1": {"root": "study"}}}
    (original / "catalog.json").write_text(json.dumps(catalog))
    monkeypatch.setenv("EHK_CATALOG", str(original / "catalog.json"))
    reference = portable_path(payload, base=original / "study")
    assert reference == "dataset:observations-1/raw/input.txt"
    assert resolve_path(PureWindowsPath(reference), base=tmp_path) == payload
    expected = sha(payload)
    moved = tmp_path / "renamed"
    shutil.copytree(original, moved)
    monkeypatch.setenv("EHK_CATALOG", str(moved / "catalog.json"))
    monkeypatch.chdir(tmp_path)
    assert resolve_path(reference, base=tmp_path, expected_sha256=expected) == moved / "study/raw/input.txt"
    typed = ResourceRef(scope="dataset", dataset_id="observations-1", path="raw/input.txt", sha256=expected)
    assert resolve_path(typed, base=tmp_path) == moved / "study/raw/input.txt"
    (moved / "study/raw/input.txt").write_text("different observation")
    with pytest.raises(ValueError, match="SHA256"):
        resolve_path(typed, base=tmp_path)


def test_mapping_is_explicit_longest_component_prefix_and_wins_over_existing_source(tmp_path, monkeypatch):
    old, moved = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    moved.mkdir()
    (old / "file").write_text("old still exists")
    (moved / "file").write_text("new")
    mapping = {"schema": 1, "roots": [{"from": str(old), "to": "new"},
                                       {"from": "E:/research/raw", "to": "new"}]}
    path = tmp_path / "locations.json"
    path.write_text(json.dumps(mapping))
    monkeypatch.setenv("EHK_PATH_MAP", str(path))
    assert resolve_path(old / "file", base=tmp_path) == moved / "file"
    assert resolve_path("e:\\research\\raw\\file", base=tmp_path) == moved / "file"
    assert ReferenceResolver().remap("E:/research/raw-other/file") is None
    with pytest.raises(ValueError, match="escapes"):
        resolve_path("E:/research/raw/../outside", base=tmp_path)


def test_manifest_paths_do_not_depend_on_cwd_or_source_checkout(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "sources").mkdir(parents=True)
    source = root / "sources/core.py"
    source.write_text("value = 3\n")
    first = source_hashes([source], root=root)
    copied = tmp_path / "other"
    shutil.copytree(root, copied)
    assert first == source_hashes([copied / "sources/core.py"], root=copied)
    monkeypatch.chdir(copied)
    assert resolve_path("sources/core.py", base=root) == source
    with pytest.raises(ValueError, match="escapes"):
        ResourceRef(scope="manifest", path="../file")


def test_catalog_rejects_unknown_dataset_and_outside_mount(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"schema": "ehk-catalog/v2", "datasets": {}}))
    resolver = ReferenceResolver(catalog=path)
    with pytest.raises(ValueError, match="not registered"):
        resolver.resolve("dataset:missing/file", base=tmp_path)
    path.write_text(json.dumps({"schema": "ehk-catalog/v2", "datasets": {"bad": {"root": "../escape"}}}))
    with pytest.raises(ValueError, match="escapes"):
        ReferenceResolver(catalog=path)


def test_external_mount_is_explicit_execution_configuration(tmp_path):
    data = tmp_path / "archive"
    data.mkdir()
    (data / "input").write_bytes(b"existing external raw")
    catalog = tmp_path / "experiment/catalog.json"
    catalog.parent.mkdir()
    catalog.write_text(json.dumps({"schema": "ehk-catalog/v2", "mounts": {"raw-volume": "../archive"},
                                  "datasets": {"external": {"mount": "raw-volume", "root": "."}}}))
    resolver = ReferenceResolver(catalog=catalog)
    assert resolver.resolve("dataset:external/input", base=tmp_path) == data / "input"
    assert resolver.portable(data / "input", base=tmp_path) == "dataset:external/input"


def test_dataset_uri_authenticates_its_content_manifest(tmp_path):
    data = tmp_path / "dataset"
    data.mkdir()
    file = data / "input"
    file.write_text("original")
    (data / "dataset.json").write_text(json.dumps({"schema": "ehk-dataset/v2", "dataset_id": "observed",
                                                   "files": {"input": {"sha256": sha(file), "bytes": file.stat().st_size}}}))
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"schema": "ehk-catalog/v2", "datasets": {
        "observed": {"root": "dataset", "manifest": "dataset.json"}}}))
    resolver = ReferenceResolver(catalog=catalog)
    assert resolver.resolve("dataset:observed/input", base=tmp_path) == file
    file.write_text("tampered")
    with pytest.raises(ValueError, match="SHA256"):
        resolver.resolve("dataset:observed/input", base=tmp_path)
    (data / "unlisted").write_text("not part of the certified dataset")
    with pytest.raises(ValueError, match="authenticated member"):
        resolver.resolve("dataset:observed/unlisted", base=tmp_path)
    with pytest.raises(ValueError, match="byte count"):
        resolver.resolve(ResourceRef(scope="dataset", dataset_id="observed", path="input", bytes=99), base=tmp_path)


def test_foreign_absolute_mount_is_rejected_and_repository_reference_is_portable(tmp_path):
    foreign = "/Volumes/research" if os.name == "nt" else "F:/research"
    mapping = tmp_path / "paths.json"
    mapping.write_text(json.dumps({"schema": 1, "roots": [{"from": "E:/old", "to": foreign}]}))
    with pytest.raises(ValueError, match="foreign absolute mount"):
        ReferenceResolver(path_map=mapping)
    repo = tmp_path / "model"
    repo.mkdir()
    source = repo / "source.py"
    source.write_text("value = 1")
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"schema": "ehk-catalog/v2", "datasets": {},
                                   "repositories": {"model": {"root": "model"}}}))
    resolver = ReferenceResolver(catalog=catalog)
    assert resolver.portable(source, base=tmp_path) == "repository:model/source.py"
    assert resolver.resolve("repository:model/source.py", base=tmp_path) == source
