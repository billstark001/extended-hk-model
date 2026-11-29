"""Read the probe's completed, file-backed collection without native JSON.

The physical SQLite schema is compact; callers receive ordinary dictionaries
with canonical U/O/P/S channels and the native scientific field names. Missing
products are unavailable, whereas an available empty table means measured zero.
Epoch reference metadata can include pair domains even when only the union
ledger was collected; reading those references does not enable pair histories.
"""
from __future__ import annotations

from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
import sqlite3

from .types import BridgeRow, Channel, Scope

SCHEMA_VERSION = 1
CHANNELS = {"U": 0, "O": 1, "P": 2, "S": 3}
SCOPES = {"pair": 1, "union": 2}
PRODUCTS = {"summaries": "summaries", "step_stats": "series", "events": "events",
            "episodes": "episodes", "group_events": "group_events", "snapshots": "snapshots"}
BOOLS = {"closing", "left_censored", "right_censored", "uncertain"}
SYMBOLS = {"type", "reason", "state"}
_ALL_SIDES = object()


class UnavailableProductError(ValueError):
    """The requested product/channel/scope was not collected."""


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Reader:
    """One completed run; use as a context manager to release SQLite handles."""

    def __init__(self, directory: str | Path, *, verify_files: bool = True):
        self.directory = Path(directory).resolve()
        self.metadata = json.loads((self.directory / "metadata.json").read_text(encoding="utf-8"))
        if self.metadata.get("schema_version") != SCHEMA_VERSION or self.metadata.get("completed") is not True:
            raise ValueError("Expected a completed collection with supported schema")
        if (type(self.metadata.get("definition_version")) is not int or self.metadata["definition_version"] != 2
                or type(self.metadata.get("branch_ledger_version")) is not int
                or self.metadata["branch_ledger_version"] not in (0, 1)):
            raise ValueError("Unsupported bridge definition or branch ledger version")
        self.selection = self.metadata["resolved_selection"]
        self.capabilities = frozenset(self.selection["products"])
        if self.metadata['branch_ledger_version'] == 0:
            self.capabilities -= {'summaries','series','events','episodes','conversions','details'}
        self.population = self.metadata["population"]
        self.source_max_step = self.metadata["source_max_step"]
        if type(self.population) is not int or self.population <= 0:
            raise ValueError("Invalid collection population")
        if type(self.source_max_step) is not int or self.source_max_step < 0:
            raise ValueError("Invalid source terminal step")
        if verify_files:
            self.verify_files()
        database = self.directory / "results.sqlite"
        self.connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
        self._closed = False
        try:
            self.connection.row_factory = sqlite3.Row
            if self.connection.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                raise ValueError("SQLite schema version differs from metadata")
            row = self.connection.execute("SELECT * FROM run_info WHERE id=1").fetchone()
            fields = ("population", "source_max_step", "definition_version", "branch_ledger_version")
            if row is None or row["completed"] != 1 or any(row[k] != self.metadata[k] for k in fields):
                raise ValueError("SQLite run metadata differs from completion manifest")
            self._symbols = {r[0]: r[1] for r in self.connection.execute("SELECT id,value FROM symbols")}
            self._domains = {r["id"]: dict(scope={1: "pair", 2: "union"}[r["scope"]],
                group_ids=[r["g0"], r["g1"]], epoch=r["epoch"])
                for r in self.connection.execute("SELECT * FROM domains")}
            self._blobs = {table: {r[1] for r in self.connection.execute(f'PRAGMA table_info("{table}")')
                                  if r[2] == "BLOB"} for table in (*PRODUCTS, "epochs")}
        except BaseException:
            self.close()
            raise

    def verify_files(self):
        """Bind analysis to the files named by the completion manifest."""
        files = self.metadata.get("files", {})
        if "results.sqlite" not in files:
            raise ValueError("Collection manifest lacks its database fingerprint")
        for name, expected in files.items():
            if Path(name).name != name or name not in ("results.sqlite", "native.msgpack.zst"):
                raise ValueError("Invalid collection file name")
            path = self.directory / name
            if path.stat().st_size != expected["bytes"] or _sha(path) != expected["sha256"]:
                raise ValueError("Collection file differs from manifest: " + name)

    def close(self) -> None:
        if not self._closed:
            self.connection.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def has_product(self, product):
        return product in self.capabilities

    def rows(self, table: str, *, channel: Channel | None = None, scope: Scope | None = None,
             side=_ALL_SIDES, epoch: int | None = None,
             group_ids: tuple[int, int] | list[int] | None = None) -> Iterator[BridgeRow]:
        """Stream selected records; side=None explicitly selects any-side rows."""
        if table not in (*PRODUCTS, "epochs"):
            raise ValueError("Unknown collection table: " + str(table))
        if table in ('epochs','summaries','step_stats','events','episodes') and self.metadata['branch_ledger_version'] == 0:
            raise UnavailableProductError('Bridge observer was not measured')
        product = PRODUCTS.get(table)
        # conversions-only intentionally exposes the events table as a partial
        # product, and its selection remains visible in metadata.
        if product and product not in self.capabilities and not (table == "events" and "conversions" in self.capabilities):
            raise UnavailableProductError("Product was not collected: " + product)
        normalized = table not in ("group_events", "snapshots")
        if channel is not None:
            if channel not in CHANNELS:
                raise ValueError("Expected canonical channel U/O/P/S")
            if channel not in self.selection["channels"]:
                raise UnavailableProductError("Channel was not collected: " + channel)
        if scope is not None:
            if scope not in SCOPES:
                raise ValueError("Expected pair or union scope")
            if table != 'epochs' and scope not in self.selection["scopes"]:
                raise UnavailableProductError("Scope was not collected: " + scope)
        if not normalized and (channel is not None or scope is not None or side is not _ALL_SIDES):
            raise ValueError("Channel/scope/side filters apply to bridge records")
        if table == "epochs" and (channel is not None or side is not _ALL_SIDES):
            raise ValueError("Epochs are shared between channels")
        if epoch is not None and (type(epoch) is not int or epoch < 0):
            raise ValueError("Epoch must be a nonnegative integer")
        if group_ids is not None and (len(group_ids) != 2
                or any(type(value) is not int or value < 0 for value in group_ids)):
            raise ValueError("group_ids must contain two nonnegative integers")
        if not normalized and (epoch is not None or group_ids is not None):
            raise ValueError("Domain filters apply to bridge records")
        filters, args = [], []
        if channel is not None:
            filters.append("t.channel=?"); args.append(CHANNELS[channel])
        if scope is not None:
            filters.append("d.scope=?"); args.append(SCOPES[scope])
        if epoch is not None:
            filters.append("d.epoch=?"); args.append(epoch)
        if group_ids is not None:
            filters.extend(("d.g0=?", "d.g1=?")); args.extend(group_ids)
        if side is not _ALL_SIDES:
            if side is not None and (type(side) is not int or side not in (0, 1)):
                raise ValueError("Side must be None, 0, or 1")
            filters.append("t.side=?"); args.append(-1 if side is None else side)
        query = f'SELECT t.* FROM "{table}" t'
        if scope is not None or epoch is not None or group_ids is not None:
            query += " JOIN domains d ON d.id=t.domain_id"
        if filters:
            query += " WHERE " + " AND ".join(filters)
        query += " ORDER BY t.id"
        cursor = self.connection.execute(query, args)
        try:
            for raw in cursor:
                row = dict(raw)
                row.pop("id")
                if table == "snapshots":
                    yield self._unpack(row["payload"])
                    continue
                for name in self._blobs[table]:
                    if row[name] is not None:
                        row[name] = self._unpack(row[name])
                for name in SYMBOLS & row.keys():
                    if row[name] is not None:
                        row[name] = self._symbols[row[name]]
                for name in BOOLS & row.keys():
                    if row[name] not in (0, 1):
                        raise ValueError("Invalid boolean collection field: " + name)
                    row[name] = bool(row[name])
                if normalized:
                    domain = self._domains[row.pop("domain_id")]
                    row.update(scope=domain["scope"], group_ids=list(domain["group_ids"]))
                    row["number" if table == "epochs" else "epoch"] = domain["epoch"]
                    if table == "epochs":
                        row.pop("channel"); row.pop("side")
                    else:
                        row["channel"] = "UOPS"[row["channel"]]
                        row["side"] = None if row["side"] == -1 else row["side"]
                yield row
        finally:
            # A suspended iterator can outlive its owner's context manager.
            if not self._closed:
                cursor.close()

    @staticmethod
    def _unpack(payload):
        import msgpack
        return msgpack.unpackb(payload, raw=False, strict_map_key=False)

    def summaries(self, **filters):
        return self.rows("summaries", **filters)

    def epochs(self, **filters):
        return self.rows("epochs", **filters)

    def series(self, **filters):
        return self.rows("step_stats", **filters)

    def events(self, **filters):
        return self.rows("events", **filters)

    def episodes(self, **filters):
        return self.rows("episodes", **filters)
