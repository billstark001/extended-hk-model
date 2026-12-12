# Recomputing original-paper statistics

The adopted indices use one measurement core. `I_p` and `I_s` are `1 - JS_distance(observed, clustered) / JS_distance(clustered, random)`. PDFs are normalized on the finite integration grid. Values can be negative and are at most one. Consensus is not required to have index zero. `I_h` averages current directed-edge endpoint concordance over positive-outdegree users and uses the baseline `epsilon-epsilon**2/4`, with a strict confidence boundary. Production measurements use Gaussian linear binning with 4081 internal nodes and the original 256-point output grid.

`I_w = integral I_h dI_p + (1-I_p(T))*I_h(T)` by default. The implementation uses chronological signed trapezoids on its own full zero-to-end adaptive grid. `--no-endpoint-complement` selects the existing integral-only convention. There is no alternate formula switch or historical multi-convention audit.

Run from the model repository using its installed environment. Set `$RawRoot` to the actual archive run root; historical F-drive paths do not identify the current mounted volume:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m experiments.paper.analyze gradation `
  --raw-root $RawRoot `
  --metadata-source original-design --origin original-data2 `
  --database outputs/paper/reanalysis_20261127/stats.sqlite --concurrency 4
```

The default `--metadata-source record` requires a real `metadata.json`. Historical accumulated-state datasets without that file require the explicit `original-design` declaration. Their parameters and collection configuration are identified as supplied from the original design, not independently recorded in raw files; RNG provenance remains unavailable. Population size is read and validated from actual history. Existing metadata cannot be overridden through this declaration. The raw files are never rewritten.

The saved-statistics modes are `gradation`, `epsilon`, and `replicate`. Generation uses canonical `main_scan`, `confidence_boundary` and `closure_comparison` profiles. Select a local history-0 check with the explicit `--design` profile; it is not inferred from a path. Omission of `--tasks` and `--limit` selects the entire design. `--tasks NAME ...` selects named tasks; `--limit N` selects a bounded prefix. `--plan-only` performs no writes. `--raw-root` selects a direct directory; the positional workspace name selects a configured entry in `sim_ws.json`. These are explicit data locations.

SQLite documents contain requested and recorded metadata separately, the metric protocol, source identities and typed, pickle-free arrays. The parent process commits results transactionally. Input identity, formula, numerical parameters and source changes invalidate cached results. A failed recomputation cannot supply a stale complete result. Repeated matching runs resume; `--force` recomputes. Incomplete selections return a nonzero command status. Figure readers reject old or missing metric protocols and mixed endpoint conventions. Multiple origins are pooled only through repeated `--origin` on the formal plotting CLIs or `EHK_STATS_ORIGINS=original-data2,original-data3`; a single source still uses `EHK_STATS_ORIGIN`. Do not set both environment selectors. Each selected source must exist, and all rows must share one analysis ID and recorded protocol. Same-named runs from different sources retain their separate identities.

Formal figures default to the original design: StructureM9 history 0 and OpinionM9 histories 0/2/6. The auxiliary `--history-scope zero` writes a separate subdirectory. See [formal plotting commands](../experiments/paper/main_scan/README.md) for the current data2/data3 database, full commands and output conventions.

Plans, tasks, parameters, source identities and statistics are explicit dataclasses. Decoders reject unknown record fields. JSON and SQLite adapters serialize these records only at their I/O boundaries; historical missing protocol fields remain missing evidence. Progress prints task starts, completed/cache counts and ETA.

`--include-pathway-probe` explicitly adds the independent supplementary P/E first-passage labels and requires the selected native probe executable. Ordinary four-index analysis requires no native executable. The descriptive `I_w` split is specified independently; it is not a first-passage classifier.

See [the workflow guide](ehk-reanalysis-20261122.md) for paired-study SQLite import, full metric collection and figure entry points.

New seeded epsilon and closure designs prescribe common initialization seeds across treatments; old source metadata is not rewritten. The primary new opinion-peak distance is 50; `--opinion-peak-distance 20` is an explicit sensitivity. Each analysis records its peak settings and Leiden seed. Database parsing is owned by `ehk.analysis.locations`; scientific origins, design and result protocols remain explicit.
