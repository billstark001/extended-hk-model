# SQLite completion and repair receipts

WAL is committed database state during a run. Keep the main database and its
WAL together until the owner has successfully sealed the database. A successful
seal means all committed frames have reached the main file; it does not require
switching out of WAL mode or truncating the WAL.

`common.storage.sqlite_lifecycle` checks every column returned by
`PRAGMA wal_checkpoint(RESTART)`. A busy or incomplete checkpoint is a failure,
even if SQLite raised no SQL exception. Stop other writers before sealing.
Do not publish successful completion until seal and close have both succeeded.
Read-only consumers do not seal the source. An unfinished write transaction
must be committed or rolled back by its owner.

Writable `DocumentStore.close()` and `RowTables.close()` seal before closing.
They attempt the real close even when sealing fails and retain the error for
repeated calls. `DocumentWriter.close()` waits for acknowledged writes and
propagates its worker's final close failure. Read-only close releases its
connection without requesting a checkpoint. Direct close with a pending write
transaction reports failure and releases the connection without committing it;
the normal `RowTables` context manager keeps its commit/rollback contract.

`DocumentStore.backup` and `RowTables.backup` use SQLite's backup API and publish
a checked, closed temporary database. Their default preserves journal mode;
`journal_mode="delete"` explicitly requests a DELETE-mode snapshot. A new
destination must not exist. Replacing an owned destination requires its exact
`expected_destination_sha256`, with exclusive output ownership. Source aliases,
source sidecars and destinations with existing SQLite sidecars are rejected.
Owned replacement hashes the old target under its cooperating-writer lock and
again before publication. A wrong SHA token leaves the target unchanged and
creates no temporary database; the caller-owned `.backup.lock` may remain.
Backup never commits or rolls back the source. An existing read-only transaction
may provide its consistent snapshot; writable sources must finish their
transaction first. A failure before publication preserves the old destination.
After atomic publication, a cleanup problem is reported by the returned
`cleanup_pending`/`cleanup_errors` fields; the new snapshot is already published.

## Native simulation completion

The SMP CLI finalizes storage before reporting successful terminal output.
Its owner-relative `<base>/.smp-storage/<UniqueName>/storage-ready.json` receipt
lives outside the raw run and binds the actual executable, standalone main
database, retained WAL, checked RESTART result and event counts. The closed main
file passes a separate read using `mode=ro&immutable=1` before publication.

Python execution adapters validate that receipt against the requested producer,
main-file bytes and terminal step/reason. A nonempty WAL must match its recorded
size and SHA256; an absent or empty WAL is allowed at this sealed boundary.
A logical finish mark without readiness can retry finalization without advancing
the completed simulation. A malformed receipt or one belonging to another
producer fails authentication. Historical read-only observation keeps its
recorded producer and does not require a retrospective readiness receipt.

The Go event driver is pinned to `go-sqlite3 v1.14.53`, embedding SQLite
3.54.1; native readiness validation requires the WAL fixes in SQLite 3.51.3 or
later. Python's `sqlite3` runtime is supplied separately by its Python
environment. Validation of the model helpers used Python 3.12.3 with SQLite
3.47.0, keeping one owning writer and quiescent storage through seal/close.
The checked busy-reader tests cover that lifecycle. Python environment
upgrades and use with concurrent checkpointers require their own validation.

## Historical repairs

A checkpoint changes the physical main-file hash even when the rows are
unchanged. Keep original main/WAL bytes and frozen source descriptors. Never
rewrite an old scientific manifest to claim that the new bytes are original.

An operator may explicitly select a reviewed container repair catalog with
`EHK_SQLITE_REPAIR_RECEIPTS=../data/repairs/catalog.json`. Catalogs use
`ehk-sqlite-repair-catalog/v1`; `root` is relative to the catalog's parent and
each `database` is a canonical POSIX path relative to that root. There are no
required drive letters. A repair records:

- Original main/WAL sizes, timestamps and SHA256 values, plus archive locations.
- Repaired main and retained WAL sizes and SHA256 values.
- Checked checkpoint status and tool/SQLite identity.
- Integrity and foreign-key checks, and a complete serialized SQLite snapshot digest proving
  both the main file alone and the main with its retained WAL match the original
  logical database.

The reader rehashes the current main and any nonempty WAL. Only matching,
explicitly trusted repairs permit the old container descriptors to authenticate
the repaired files. All other members retain their usual content or legacy
size/timestamp checks. The proven redundant WAL is omitted from new input
identities, making those identities stable if that WAL is later absent. Changed
main bytes or a changed nonempty WAL fail authentication. AppleDouble metadata
is excluded from raw input identities.

Receipts describe a storage transformation, not a new scientific calculation or
the identity of the original simulation producer. Source-code compatibility
receipts remain separate and require their own exact reviewed source maps.

After successful sealing, a disconnected copy of the main file can be read
without the WAL. Never remove a WAL from an active writer, including a process
that resumes a previously sealed run. Any later write requires sealing again.
