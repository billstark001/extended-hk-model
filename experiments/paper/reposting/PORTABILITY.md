# Portable reposting studies

New bridge studies declare `path_schema: 2`. Task sources, selected raw roots, statistics databases and the probe executable are recorded relative to the study directory, or as `dataset:<id>/<path>` references when `EHK_CATALOG` registers them. A path is never resolved against the process working directory after it has been stored. The study's scientific ID excludes these declared locations; the complete manifest still has its own byte/content hash.

History imports and new native records similarly store `raw.path` relative to the history dataset. Imported producer manifests, measured arrays, timing and raw hashes keep their original identity. Analysis authenticates the stored documents, but excludes raw and producer-study locators from its derived input identity. It does not require a mounted original raw volume.

Existing manifests and SQLite observations are not rewritten. To open their historical absolute references from a new location, provide an explicit map:

```json
{
  "schema": 1,
  "roots": [
    {"from": "E:/previous/history", "to": "reposting/history"}
  ]
}
```

`to` is relative to the map file's directory. Set `EHK_PATH_MAP` to that file. The longest matching old root wins, even if the old tree still exists. Different datasets can have separate map entries; no basename or latest-date search is performed. For new layouts, prefer a dataset catalog over sibling `../` paths.

Bridge offline analyses authenticate the original manifest and receipt bytes before resolving protected input locations. Unmounted foreign operating-system paths remain explicitly marked historical provenance; they do not force an offline reader to invent a local path. Once explicitly mapped, their resolved locations again participate in output-overlap checks.

Content-hashed raw identities tolerate copying without preserving timestamps. Legacy bulk descriptors still require their original size/timestamps, unless an authenticated `EHK_CONTENT_RECEIPT` supplies the missing content SHA values. Discovery certificates likewise retain their old bytes: when only copied payload timestamps differ, the reader verifies the metadata-bound payload SHA values before accepting them.

Finished bridge collections can be checked without a compiler or a current producer binary. Starting pending work still authenticates the frozen original binary. A transport-only source update additionally requires `EHK_SOURCE_COMPATIBILITY`, with exact old/new source hashes and `reason: "transport-only"`. A changed binding-tree fingerprint requires an explicit `binding_trees` old/new pair in the same review. Unknown source, parameter, raw-content or producer changes remain errors. Compatibility creates a separate receipt; it never assigns the new implementation to the original producer or modifies its manifest.

Recommendation publication inputs use the preparation directory as the base for stored bundle and raw-path references. The publication reader keeps all bundle, plan, canonical receipt and scalar-point checks after relocation. Its numerical source compatibility is the same explicitly reviewed contract used by the alignment collector.

The relocation tests exercise history import recovery, full-grid SQLite reanalysis, bridge offline reading/reanalysis, preparation-relative publication raw reading, changed-content rejection and different working directories. Native SMP checkpoint recovery is covered by its own protocol and integration tests.
