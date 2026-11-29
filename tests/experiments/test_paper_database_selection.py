"""Exact reader inputs are explicit, validated and independent of writer paths."""

import json

import pytest

from experiments.paper import paths


@pytest.fixture(autouse=True)
def clear_databases(monkeypatch):
    monkeypatch.delenv("EHK_STATS_DATABASES", raising=False)


def test_resolve_explicit_environment_and_registered_default(tmp_path, monkeypatch):
    first, second = tmp_path / "first.sqlite", tmp_path / "second with spaces.sqlite"
    first.touch()
    second.touch()
    monkeypatch.setattr(paths, "statistics_database", lambda: first)
    assert paths.resolve_statistics_databases() == (first,)
    monkeypatch.setenv("EHK_STATS_DATABASES", json.dumps([str(first), str(second)]))
    assert paths.resolve_statistics_databases() == (first, second)
    assert paths.resolve_statistics_databases(second) == (second,)
    assert paths.resolve_statistics_databases(str(first)) == (first,)


@pytest.mark.parametrize("raw", ['not-json', '"single.sqlite"', '{}', 'null', '[]', '[""]', '[1]'])
def test_reject_invalid_environment_selection(raw, monkeypatch):
    monkeypatch.setenv("EHK_STATS_DATABASES", raw)
    with pytest.raises(ValueError, match="JSON array|nonempty"):
        paths.resolve_statistics_databases()


def test_reject_duplicate_and_missing_paths_before_loading(tmp_path):
    database = tmp_path / "stats.sqlite"
    database.touch()
    with pytest.raises(ValueError, match="duplicate statistics database"):
        paths.resolve_statistics_databases([database, database.parent / "." / database.name])
    with pytest.raises(FileNotFoundError, match="missing.sqlite"):
        paths.resolve_statistics_databases([database, tmp_path / "missing.sqlite"])
    with pytest.raises(ValueError, match="nonempty"):
        paths.resolve_statistics_databases([])
