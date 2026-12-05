"""Explicit read-only input locations for shared microscopic statistics."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from common.io.references import resolve_path
from common.settings import environment_value, register_path

StatisticsDatabases = str | Path | Sequence[str | Path]
STAT_INPUT = register_path("SIMULATION_STAT_DIR", "outputs/experiments/paper")


def statistics_database() -> Path:
    return STAT_INPUT.resolve() / "stats-v3.sqlite"


def resolve_statistics_databases(database: StatisticsDatabases | None = None) -> tuple[Path, ...]:
    """Resolve exact inputs without scanning a directory or silently dropping an unavailable source."""
    if database is None:
        raw = environment_value("EHK_STATS_DATABASES")
        if raw is None:
            database = (statistics_database(),)
        else:
            try:
                database = json.loads(raw)
            except json.JSONDecodeError as error:
                raise ValueError("EHK_STATS_DATABASES must be a JSON array of database paths") from error
            if not isinstance(database, list):
                raise ValueError("EHK_STATS_DATABASES must be a JSON array of database paths")
    paths = [database] if isinstance(database, (str, Path)) else list(database)
    if not paths:
        raise ValueError("database selection must be nonempty")
    result = []
    for item in paths:
        if not isinstance(item, (str, Path)) or not str(item).strip():
            raise ValueError("database selection must contain nonempty paths")
        path = resolve_path(item, base=Path.cwd())
        if path in result:
            raise ValueError(f"duplicate statistics database: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"statistics database does not exist: {path}")
        result.append(path)
    return tuple(result)
