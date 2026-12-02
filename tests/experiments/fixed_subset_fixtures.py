"""Compact native-schema fixtures for the migrated fixed-subset contracts."""

import hashlib
import sqlite3
from pathlib import Path

from common.io.json import atomic_json


def write_store_fixture(
    directory, profiles, *, population=1, terminal=2, products=("summaries", "series"), episodes=None
):
    """Encode ordinary aggregate rows into the production reader's compact schema."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "results.sqlite"
    connection = sqlite3.connect(path)
    try:
        connection.executescript(
            "PRAGMA user_version=1;"
            "CREATE TABLE run_info(id INTEGER PRIMARY KEY,population,source_max_step,definition_version,branch_ledger_version,completed);"
            "CREATE TABLE symbols(id INTEGER PRIMARY KEY,value TEXT);"
            "CREATE TABLE domains(id INTEGER PRIMARY KEY,scope,g0,g1,epoch);"
        )
        connection.execute("INSERT INTO run_info VALUES(1,?,?,?,?,1)", (population, terminal, 2, 1))
        domains, symbols = {}, {}
        for table in ("summaries", "step_stats", "episodes") if episodes is not None else ("summaries", "step_stats"):
            encoded = []
            for channel, profile in profiles.items():
                source = (
                    profile.summaries
                    if table == "summaries"
                    else profile.series
                    if table == "step_stats"
                    else episodes.get(channel, ())
                )
                for item in source:
                    row = dict(item)
                    domain = row.pop("scope"), tuple(row.pop("group_ids")), row.pop("epoch")
                    if domain not in domains:
                        domains[domain] = len(domains) + 1
                        connection.execute(
                            "INSERT INTO domains VALUES(?,?,?,?,?)",
                            (domains[domain], {"pair": 1, "union": 2}[domain[0]], *domain[1], domain[2]),
                        )
                    row.update(
                        domain_id=domains[domain],
                        channel="UOPS".index(channel),
                        side=-1 if row.get("side") is None else row["side"],
                    )
                    for field in ("reason", "state", "type"):
                        if field in row and row[field] is not None:
                            value = row[field]
                            if value not in symbols:
                                symbols[value] = len(symbols) + 1
                                connection.execute("INSERT INTO symbols VALUES(?,?)", (symbols[value], value))
                            row[field] = symbols[value]
                    encoded.append(row)
            fields = list(dict.fromkeys(("domain_id", "channel", "side", *(field for row in encoded for field in row))))
            connection.execute(
                'CREATE TABLE "'
                + table
                + '"(id INTEGER PRIMARY KEY,'
                + ",".join('"' + field + '" INTEGER' for field in fields)
                + ")"
            )
            connection.executemany(
                'INSERT INTO "'
                + table
                + '"('
                + ",".join('"' + field + '"' for field in fields)
                + ") VALUES("
                + ",".join("?" for _ in fields)
                + ")",
                [tuple(row.get(field) for field in fields) for row in encoded],
            )
        connection.commit()
    finally:
        connection.close()
    metadata = dict(
        schema_version=1,
        completed=True,
        population=population,
        source_max_step=terminal,
        definition_version=2,
        branch_ledger_version=1,
        sampled=False,
        resolved_selection=dict(channels=list(profiles), scopes=["union"], products=list(products)),
        files={"results.sqlite": dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())},
    )
    atomic_json(directory / "metadata.json", metadata, compact=True)


def complete_profile(channel="U"):
    """A left-censored bridge loses then regenerates; no never-seen risk."""
    from ehk.bridges.statistics import COUNTS, EXPOSURES, Profile

    base = dict(
        scope="union",
        group_ids=[0, 0],
        epoch=1,
        channel=channel,
        side=None,
        population=1,
        known=1,
        never_seen=0,
        unknown=0,
        closing=False,
        **{field: 0 for field in COUNTS + EXPOSURES},
        uncertain_formations=0,
        uncertain_losses=0,
        uncertain_regenerations=0,
        unknown_entries=0,
        unknown_exits=0,
    )
    rows = (
        dict(base, step=0, interval_start=0, interval_end=0, active=1, seen_inactive=0, initial_present=1),
        dict(
            base,
            step=1,
            interval_start=0,
            interval_end=1,
            active=0,
            seen_inactive=1,
            active_holder_rounds=1,
            known_holder_rounds=1,
            losses=1,
        ),
        dict(
            base,
            step=2,
            interval_start=1,
            interval_end=2,
            active=1,
            seen_inactive=0,
            seen_inactive_holder_rounds=1,
            known_holder_rounds=1,
            regenerations=1,
        ),
        dict(
            base, step=2, interval_start=2, interval_end=2, active=1, seen_inactive=0, closing=True, censored_episodes=1
        ),
    )
    summary = dict(
        scope="union",
        group_ids=[0, 0],
        epoch=1,
        channel=channel,
        side=None,
        start=0,
        end=2,
        **{field: sum(row[field] for row in rows) for field in COUNTS + EXPOSURES[:-1]},
    )
    return Profile(channel, 1, 2, (summary,), rows)
