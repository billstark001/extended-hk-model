"""Read primary statistics snapshots while retaining each source's provenance."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from common.io.references import portable_path
from common.storage.documents import DocumentStore, decode_document
from ehk.analysis.locations import resolve_statistics_databases
from ehk.analysis.records import StatisticsStore

PRIMARY_READER_SOURCES = (
    "experiments/paper/validation/pathway_metrics/primary_sources.py",
    "src/ehk/analysis/locations.py",
    "src/ehk/analysis/records.py",
    "src/common/storage/documents.py",
    "src/common/storage/sqlite_lifecycle.py",
    "src/ehk/analysis/sqlite_repairs.py",
)


@dataclass(frozen=True)
class SavedStatisticsDocument:
    database: Path
    key: str
    body: str
    updated_ns: int
    document: dict


def primary_database_paths(database, *, base=None):
    """Record every primary source in read order, including a single input."""
    return tuple(
        portable_path(path, base=base) if base is not None else str(path.resolve())
        for path in resolve_statistics_databases(database)
    )


def statistics_documents(database, *, analysis_id=None, origins=None):
    """Iterate detached, read-only documents without conflating repeated runs.

    The exact saved body and timestamp remain available for snapshot receipts.
    Filters apply before cross-source identity and protocol checks.
    """
    conditions = ["namespace=?"]
    parameters = [StatisticsStore.namespace]
    if analysis_id is not None:
        conditions.append("json_extract(body,'$.analysis_id')=?")
        parameters.append(analysis_id)
    if origins is not None:
        origins = tuple(origins)
        if not origins:
            raise ValueError("primary origins must be nonempty")
        conditions.append("json_extract(body,'$.origin') IN (" + ",".join("?" for _ in origins) + ")")
        parameters.extend(origins)
    query = "SELECT key,body,updated_ns FROM documents WHERE " + " AND ".join(conditions) + " ORDER BY key"
    identities = set()
    protocols = {}
    for path in resolve_statistics_databases(database):
        path = path.resolve()
        with DocumentStore(path, readonly=True) as store:
            store.connection.execute("BEGIN")
            for key, body, updated in store.connection.execute(query, parameters):
                wire = json.loads(body)
                identity = (wire.get("analysis_id"), wire.get("origin"), wire.get("name"))
                if identity in identities:
                    raise ValueError(f"duplicate source identities in primary statistics selection: {identity}")
                identities.add(identity)
                cohort = (wire.get("analysis_id"), wire.get("mode"))
                protocol = wire.get("protocol")
                if cohort in protocols and protocols[cohort] != protocol:
                    raise ValueError("incompatible recorded analysis protocols in primary statistics selection")
                protocols[cohort] = protocol
                yield SavedStatisticsDocument(path, key, body, updated, decode_document(wire))
