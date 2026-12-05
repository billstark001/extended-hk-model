# Portable data and checkpoint recovery

Scientific identities bind observed content, producer identities and scientific
parameters. Checkout directories, dataset mounts and output folders are execution
locations. The shared implementation is `common.io.references`.

## Persistence policy for new records

New manifests, plans, receipts, report metadata and checkpoint options must use
POSIX relative paths with a documented owner base, or explicit dataset/repository
references. Resolve them against that owner, never process cwd. Use
`portable_path` when writing and `resolve_path` when reading model references;
native SMP jobs use their declared job/run bases instead of catalog URIs.
Cross-drive model references require an explicit catalog mount and must fail rather
than fall back to a stored absolute path.

Scientific and reusable report identities bind content hashes and semantic
roles/member names. Output folders and source locations are excluded. Runtime
arguments, local mount configuration, console output and in-memory API results
may contain absolute locations. Original frozen legacy documents retain their
recorded bytes and are read through the explicit compatibility adapters below.

Any new or changed persistent path field must declare its base and be covered by
a copied-tree test using a different cwd. Tests must also keep content and
producer authentication intact after relocation.

## Reference bases

- Existing string fields use POSIX paths relative to their owner manifest or
  dataset, as documented by each workflow. They never implicitly use process cwd.
- With `EHK_CATALOG`, writers prefer `dataset:<id>/<path>` or
  `repository:<id>/<path>`. New consumers can use typed `ResourceRef` values with
  scope, relative path, identity, SHA256 and byte count.
- Catalog schema `ehk-catalog/v2` declares dataset roots relative to the catalog
  file. Explicit external mounts and repository roots are execution configuration.
- Dataset schema `ehk-dataset/v2` lists authenticated file members. Unknown files,
  mismatched identities, conflicting sizes, changed SHA and root escapes fail.
  A dataset directory reference delegates member authentication to its owner.

```json
{
  "schema": "ehk-catalog/v2",
  "datasets": {
    "observed-content-id": {"root": "reposting/history", "manifest": "dataset.json"}
  },
  "repositories": {"model": {"root": "<local checkout>"}, "smp": {"root": "<local checkout>"}}
}
```

Use `EHK_PATH_MAP` for legacy absolute paths. SMP accepts the same file through
`--path-map`. Longest complete-component prefixes win, including when the old
source still exists. A missing mapped file never falls back to the old tree.
`to` is path-map-parent-relative or an explicit native absolute mount; foreign
absolute targets are rejected instead of becoming relative filenames.

```json
{"schema": 1, "roots": [{"from": "E:/old/experiment", "to": "reposting/history"}]}
```

Original frozen JSON, SQLite and receipt bytes remain unchanged. A path map does
not bypass content checks or permit rewriting old SHA fields.

## Content and legacy evidence

New raw-statistics fingerprints hash all selected files and exclude directories
and mtimes. Same-size changes with preserved timestamps are detected. Legacy
unhashed bulk descriptors retain their original size/mtime checks. Only an
independently verified `EHK_CONTENT_RECEIPT` with schema
`ehk-content-crosswalk/v1`, exact old descriptor fingerprint and per-file SHA can
authenticate a legacy copy whose filesystem changed timestamp precision.

New historical-import IDs use authenticated source-relative/raw-relative members.
Repeated legacy imports first authenticate the old absolute-path ID formula,
receipt, exact membership and all source hashes. Reuse leaves old document bytes
and timestamps unchanged. A different or mixed input requires a new destination.

Bundles encode locations against their final `data/study` directory rather than
temporary export names. Native observations may return absolute directories in
memory; persisted paired observations use `raw_record`. `task_digest` continues
to authenticate the complete stored document, separately from scientific IDs.

## Native recovery and producer identity

The model writer uses SMP `path_base="job"`: `base_path` is job-parent-relative
and exposure traces are run-relative. These native job fields are not catalog
URIs, even when `EHK_CATALOG` is set. Stored paired trace receipts declare their
dataset-relative base; direct native receipts declare the run base.

SMP loads legacy job/checkpoint paths through the explicit map in memory. It
preserves the physical state, RNG, observation windows, switch state and trace
position. New checkpoints authenticate the gzip prefix before recovery; altered
or missing prefixes fail without replacing or truncating them. See the SMP
repository's `docs/persistent-paths.md`.

Producer checks remain strict. A new binary has a new SHA. Native restoration of
an old snapshot does not silently change a paired study's frozen per-arm binding.
Reading completed old results needs no replacement producer. Continuing an
unfinished paired study with a different binary requires a reviewed execution
upgrade or a new versioned destination, with its actual producer recorded.

## Source compatibility and reanalysis

`EHK_SOURCE_COMPATIBILITY` registers exact reviewed transport-only source hash
pairs or complete source-set transitions. Scientific settings and measurement
logic remain checked. Unknown source changes fail, and compatibility receipt SHA
is recorded. Do not label a numerical-method change as a path change.

Offline readers authenticate historical inputs under their recorded protocol;
new analysis records its own implementation separately. Collectors that produce
new measurements impose stricter source/producer checks. Owner details are in
`experiments/paper/reposting/PORTABILITY.md` and
`experiments/paper/validation/PORTABILITY.md`.

Regression coverage includes copied trees, different cwd, mapping precedence,
cached reanalysis, legacy imports, restored checkpoints and rejection of content
or protocol changes. One-off migration controllers, executables, copy state,
local mount configuration and acceptance datasets belong outside Git.
