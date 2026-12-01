# Research-sized benchmark corpus

This module does not change production storage or original data. Corpus v3 reads explicitly selected, frozen analysis and staged-study SQLite databases in read-only mode, plus saved NPZ grids. The staged plan and committed task/arm identities are authenticated with the current typed study reader. Each transformed summary retains its own document hash. Dataset preparation and byte-size estimates run outside database timing windows. Missing sources and nonempty source WAL files cause explicit errors.

The corpus has three profiles:

| Profile | Documents | Data status |
| --- | ---: | --- |
| `actual_available` | Selected committed task count | Real staged SQLite summaries, transposed into array-bearing documents; numerical values are retained. |
| `full_paper` | 14,099 | Calibrated synthetic extension: 1,600 `confidence_boundary` + 12,288 `main_scan` + 11 `pathway_cases` + 200 `closure_comparison`. |
| `versioned_2x` | 28,198 | The same full-paper coordinates with two distinct synthetic analysis revisions. |

The corpus does not include the original main-scan wide database or bulk raw runs. Consequently, `full_paper` is **not the recovered full scientific dataset**. No generated trajectory should be used as a model result or model validation.

## Historical calibration and current selection

The figures below describe the earlier corpus-v2 campaign. A new selection measures its own counts, observation lengths, final-opinion dimensions and probe shapes; these historical numbers are not substituted for missing inputs.

- The local final analysis smoke database contains three real 16-node/16-step statistics documents. They have 61 fields and encoded sizes 10,866–11,045 bytes; metadata is 960–964 bytes, protocol 3,480 bytes, and raw-file provenance 1,886–1,892 bytes. These documents define schema/provenance overhead, not the distribution of full-run trajectory lengths.
- The 496 real staged reference summaries each contain 129 observations. Their 3,824 real follow-up arms each contain 33 observations. All 4,320 real arm summaries have 500 final opinions.
- Eleven saved mechanism NPZ files each contain 27 numeric arrays: three vectors of length 11, one length-201 grid, and 23 matrices of shape `(11,201)`, totaling 408,696 numeric bytes per original file.

`full_paper` transfers the selected study's measured observation-length mixture to the selected original-analysis schema. This transfer is an explicit storage-size assumption; it is not a measurement of adaptive sampling in the offline main scan. Only the 11 `pathway_cases` documents receive the measured probe-grid shapes. Float64 curves, clustered final opinions, source-layout identities and analysis revisions vary deterministically per document. Independent small perturbations avoid a corpus made by repeating one compressible document. Synthetic horizons between 1,024 and the original 20,000-step cap are not inferred stopping-time estimates.

`actual_available` retains the real `separation`, concordance and exposure counter names; these are not relabeled as the main paper's `I_p/I_h`. It contains the real reference and all available stage/arm histories from each saved result. It does not claim that the separately stored raw simulation files were loaded.

## Shared interface

```python
from experiments.storage_benchmark.corpus import (
    SourcePaths, load_sources, get_profile, iter_documents, document_at,
)
from pathlib import Path

sources = load_sources(SourcePaths(Path("/actual/stats.sqlite"), Path("/actual/staged"), Path("/actual/probes")))
description = get_profile("full_paper", sources=sources)
first = document_at(0, "full_paper", sources=sources)
for document in iter_documents("full_paper", limit=32, sources=sources):
    pass
```

All adapters receive the same `_id`, top-level query scalars, `metadata`, `protocol`, `source`, and a flat `payload` dictionary containing only NumPy arrays. Named paths retain observation meanings, for example `reference.pathway.separation` and `stages.early.hold.exposure.rewires`. Scalars use the production names `origin`, `mode`, `analysis_id`, `recsys_type`, `decay`, `rewiring`, `repost_rate`, `tolerance`, `post_retain_count`, `complete`, `stale`, and `name`. Arrays must pass through one common recursive codec and digest policy for every adapter; the corpus itself does not select an encoding or compressor.

`get_profile()` includes measured source paths and SHA-256 hashes, real schema row hashes, measured dimensions/counts, the fixed generation seed, and every synthetic assumption. First-revision documents are identical across `full_paper` and `versioned_2x`; a second revision keeps the task identity but changes its analysis identity and numerical payload. Generation is independent of access order and worker scheduling.

The current revision is `research-storage-corpus-v3`. Real typed task and metadata objects are serialized at the corpus boundary. Scientific profile names remain current throughout generation, mechanism selection, preflight and query anchoring. Source packs carry authenticated SQLite summary identities and use explicit dependency passing rather than replacing module-level loader functions. Sorted mechanism array traversal preserves exact dtype, shape and bytes after the source-pack roundtrip. Prepare a fresh campaign; earlier source-pack layouts are not migrated or aliased.

In the earlier corpus-v2 inspection, all 496 transformed actual documents occupied 62.92 MB as arrays and 52.12 MB with the NumPy-NPY/zlib/base64 JSON codec, with 248–279 array fields each. A stratified synthetic sample suggested approximately 256 MB for `full_paper` and 524 MB for `versioned_2x`. These are historical preparation-time extrapolations, not measurements for a newly selected corpus or backend, and exclude indexes, journals, page overhead and peak transient memory.
