# SQLite completion and snapshots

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

## Source authentication

Source descriptors authenticate the actual member set and bytes, including any
nonempty WAL. AppleDouble metadata and transient SHM files are excluded. A
checkpoint changes the physical main-file hash even when its rows are unchanged;
the resulting data requires descriptors of its current content. Original frozen
manifests and producer identities remain provenance of the original data.

Publish a transformed dataset through its ordinary manifests and content
fingerprints. Keep original files and transformation audit records outside the
active dataset. Source-code compatibility is separate and requires exact reviewed
source maps.

After successful sealing, a disconnected copy of the main file can be read
without the WAL. Never remove a WAL from an active writer, including a process
that resumes a previously sealed run. Any later write requires sealing again.
