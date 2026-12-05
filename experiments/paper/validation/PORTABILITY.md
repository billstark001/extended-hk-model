# Portable validation inputs and recovery

Validation uses the shared `common.io.references` resolver. Set `EHK_CATALOG`
to an explicit catalog when datasets have independent roots. References emitted
by preparation, report and study writers use dataset URIs when registered;
otherwise their POSIX relative strings are anchored at the owning manifest
directory, never the process working directory.

For an unchanged legacy package, set `EHK_PATH_MAP` to an explicit schema-1
mapping. A mapping is applied before an old absolute location is opened, even
when that old location still exists. It does not edit a frozen manifest or
SQLite document. All original file, table, producer, metadata and protocol
authentication remains active.

Preparation stores raw and bundle references relative to `preparation.json`.
Collection workers resolve these references against the preparation directory.
Explicit raw mounts are execution inputs; they are excluded from new
`CollectionConfiguration` fingerprints. A cached receipt still checks the
mounted raw file hashes, so mounting a different observation cannot reuse the
original measurement. Missing media may retain an already authenticated result;
it never causes an unavailable path to be newly measured or filled with zeros.

Numerical collection fingerprints exclude preparation, baseline and baseline
report locations. Input package hashes, selection, actual observation provenance,
measurement settings, implementation hashes and endpoint policy remain part of
the configuration. Source hash keys are repository/package relative. Historical
`workers` execution metadata is adapted in memory to `concurrency`; the original
JSON and its hash stay unchanged.

Reading an authenticated historical numerical result does not require its
report to have been produced by today's reporting code. A new report separately
records its current paired-analysis implementation and the baseline's recorded
paired-analysis implementation. This is important for historical baselines that
precede the current normalized-JS start validation or actual-endpoint handling.
Matching results on a fixed authenticated cohort are not source-wide equivalence.

Continuing measurements is stricter. If a frozen baseline's reader source hashes
differ only through reviewed transport changes, `EHK_SOURCE_COMPATIBILITY` may
name an explicit receipt:

```json
{
  "schema": 1,
  "sources": [
    {
      "repository_id": "model",
      "path": "experiments/paper/validation/pathway_metrics/alignment/raw.py",
      "old_sha256": "<exact recorded SHA256>",
      "new_sha256": "<exact current SHA256>",
      "reason": "transport-only"
    }
  ]
}
```

Every changed hash needs an exact reviewed pair. The source set, versions,
distance parameters, sampling rules and all other scientific settings must still
match. Unknown source changes are rejected. The compatibility receipt's SHA is
recorded in new numerical configurations; do not use a transport receipt to
authorize changes to numerical or statistical methods.

Simulator build authentication compares source content, patches, compiler and
flags, not the source checkout's mount. The saved binary reference is relative
to its build manifest; the runtime API returns the executable's current absolute
path. Study recovery likewise excludes only build execution locations. Binary
or source changes still require a new study. Op6 render-only authentication uses
the frozen study and analysis hashes instead of comparing directory strings.

`tests/experiments/test_validation_portability.py` covers copying a prepared
SQLite chain, changing the working directory, reusing analysis/report caches,
moving raw mounts and native sources independently, preserving legacy receipts,
and rejecting modified raw, bundle, source or study content.
