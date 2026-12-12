# Offline source metadata normalization (v1)

Run from the model checkout in its Python environment:

```sh
python -m tools.data.normalize_sqlite_sources --dataset /data/ehk --plan /audit/plan.json
python -m tools.data.normalize_sqlite_sources --dataset /data/ehk --plan /audit/plan.json --apply
```

The first command is a read-only dry-run. The second archives verified original metadata and updates its existing SQLite documents in a transaction. It records durable intent, checks sealing, closes the writer, and independently verifies the main file before recording completion. Repeating `--apply` resumes the same plan, including a committed transaction whose WAL had not yet reached the main file. No candidate database is required for that recovery; retain the plan's `.work` directory and its prepared packet/journal.

Stop writers first. Raw data must already be independently sealed and use normal portable job/checkpoint locators. This command does not checkpoint raw SQLite, rewrite a job or a binary checkpoint, or prove a raw container conversion's scientific equivalence. Keep those prior conversion proofs and original raw files in the external audit package. Nonempty raw WALs and legacy job locators are rejected. No ordinary reader imports this migration or reads its journal.

The dataset and plan arguments are execution locators and may be absolute. New paths inside the plan are POSIX relative: database/archive paths are relative to the dataset; input references are relative to the plan file. `old_roots` names exact historical absolute prefixes solely for this offline conversion. Archive and staging directories must be separate from all raw source trees. The default staging directory is `<plan-stem>.work` beside the plan. Files use explicit UTF-8.

Plan schema:

```json
{
  "schema": "ehk-sqlite-source-normalization/v1",
  "archive": "audits/source-normalization-v1",
  "old_roots": ["/old/mount/ehk"],
  "source_identities": {"path": "sources.json", "sha256": "<64 lowercase hex>"},
  "databases": [
    {
      "path": "study/statistics/stats.sqlite",
      "kind": "statistics",
      "namespace": "ehk-paper-statistics-v3",
      "count": 200,
      "before": {"size": 123456, "sha256": "<64 lowercase hex>"}
    }
  ]
}
```

`sources.json` is a mapping from dataset-relative raw run to an ordinary `InputIdentity` dictionary produced by `ehk.analysis.statistics.source_identity`. Every member needs its full SHA256. The tool validates canonical unique sorted members, the content fingerprint, the declared owner, and the current raw bytes. Directory/mtime differences caused by copying do not change content identity. The active stored source directory is relative to its output database owner. Old mount prefixes must be explicitly listed; basename or cwd guesses are never used. Ambient reader catalogs/path maps are rejected.

Supported document kinds are deliberately limited:

| Kind | Namespace | Changes |
| --- | --- | --- |
| `statistics` | `ehk-paper-statistics-v3` | Ordinary source plus the content-based task fingerprint; the historical full-source task fingerprint must first match exactly. |
| `controls` | `controls.arm_metrics` | Ordinary source and `arm_identity_key`, through the normal `put_arm_measurement` boundary; replace old keys with the same number of new rows. |
| `collection` | `metric_comparison.paths` | Only the exact owned `raw_sha256.events.db` value and removal of its archived WAL member. |

For collections also provide `profile_roots`, an explicit profile-to-dataset-path mapping, and `containers`, a plan-relative SHA-bound reference. Its JSON is a list of audited entries containing `database`, `before.main`, `before.wal`, and `after.main` size/SHA descriptors. The existing offline `ehk-sqlite-repair-catalog/v1` audit is accepted as an input to this one-time tool; it is never configured in or consulted by a reader. Current main bytes must match the audited after image. Identity/profile/raw-record selects the entry; there is no global old-hash replacement or profile alias.

All scientific values, encoded arrays, complete recorded analysis protocols, versions, real historical producers, unrelated raw hashes and other namespaces remain unchanged. Unknown schemas, missing conventions, key collisions, stale hashes, unexpected journals or source changes fail before publication. Originals are copied and reread before mutation, including preexisting zero-byte WAL or rollback-journal members. SQLite's normal close may clean those empty active sidecars; the migration does not recreate them. Main-file physical SHA after SQL publication may differ from another SQLite layout with the same exact logical rows; the journal records the actual published SHA.

This is a versioned offline migration, not a new scientific calculation. There is no reader compatibility registry, repair environment variable or old-key fallback. Data produced by the migration uses the existing ordinary schemas.
