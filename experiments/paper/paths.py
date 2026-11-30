"""Path registrations for paper experiments."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from common.settings import environment_value, register_path

StatisticsDatabases = str | Path | Sequence[str | Path]

STAT_INPUT = register_path("SIMULATION_STAT_DIR", "outputs/experiments/paper")
MAIN_SCAN_OUTPUT = register_path("EHK_MAIN_SCAN_OUTPUT_DIR", "outputs/experiments/paper/main_scan")
CONFIDENCE_BOUNDARY_OUTPUT = register_path("EHK_EPSILON_SCAN_OUTPUT_DIR", "outputs/experiments/paper/epsilon_scan")
REPLICATE_OUTPUT = register_path("EHK_REPLICATE_OUTPUT_DIR", "outputs/experiments/paper/replicate")
PATHWAY_FORMATION_OUTPUT = register_path("EHK_MECHANISM_OUTPUT_DIR", "outputs/experiments/paper/mechanism_cases")
NETWORK_STRUCTURE_OUTPUT = register_path("EHK_PATHWAY_OUTPUT_DIR", "outputs/experiments/paper/pathway_index")
ILLUSTRATION_OUTPUT = register_path("EHK_ILLUSTRATION_OUTPUT_DIR", "outputs/experiments/paper/illustrations")


def statistics_database():
    return STAT_INPUT.resolve() / "stats-v3.sqlite"


def resolve_statistics_databases(database: StatisticsDatabases | None = None) -> tuple[Path, ...]:
    """Resolve the exact read-only inputs; the analysis writer still uses one DB.

    Explicit paths override ``EHK_STATS_DATABASES``, a JSON array of paths. With
    neither supplied, use the registered single-database location. Never infer
    files from directory contents or silently skip an unavailable input.
    """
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
    if isinstance(database, (str, Path)):
        database = (database,)
    if not isinstance(database, Sequence) or not database:
        raise ValueError("database selection must be a nonempty sequence of paths")
    paths = []
    for item in database:
        if not isinstance(item, (str, Path)) or not str(item).strip():
            raise ValueError("database selection must contain nonempty paths")
        path = Path(item).expanduser().resolve()
        if path in paths:
            raise ValueError(f"duplicate statistics database: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"statistics database does not exist: {path}")
        paths.append(path)
    return tuple(paths)
