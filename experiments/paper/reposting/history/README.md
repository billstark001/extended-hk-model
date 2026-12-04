# Recommendation history and reposting

This study compares StructureM9 and OpinionM9 at `kh=0,2,6` and `p=0,.1,.25,.5`, over twelve fixed alpha/q coordinates and six authenticated initial-state blocks: **1,728 trajectories**, 72 per policy/kh/p condition. Uncertainty uses six independent blocks; parameter cells within a block are not independent repeats.

The grid was selected from historical Figure 3 StructureM9 SbP-like outcomes before the Structure pilot. Opinion was subsequently added. The completed exploratory pilot was **promoted to this formal workflow on 2026-12-04, after results were available**. It is a fixed selected-grid study, not a preregistered or random sample of the parameter domain. All outcomes, including capped runs, are retained.

## Reproduce from an empty data directory

No manuscript checkout, archived statistics, selection CSV or pilot data are required. The twelve selected coordinates, seed protocol and scientific parameters are source design in `design.py`. All initial states are generated from these seeds. Install this model repository and Go, and provide the public SMP checkout. The reference production SMP revision is `bc2fc2da1618e3c7d4fe0b1b50e87a476d92d1ac`; the measurement numerical revision is 6. Actual source/binary and measurement identities are frozen at execution.

```powershell
python -m experiments.paper.reposting.history --help
python -m experiments.paper.reposting.history prepare --study DATASET
python -m experiments.paper.reposting.history run --study DATASET --micro-root SMP_SOURCE --concurrency 6
python -m experiments.paper.reposting.history status --study DATASET
python -m experiments.paper.reposting.history analyze --study DATASET --output ANALYSIS
python -m experiments.paper.reposting.history plot --analysis ANALYSIS --output FIGURES --layout pairedheatmap
```

Choose external paths for `DATASET`, `ANALYSIS` and `FIGURES`. No generated observations, selection results, analysis tables or rendered figures belong in the model repository. The complete fresh-generation route above never calls the optional importer. Original selection evidence is archival paper material, not an input required to regenerate the fixed design.

## Optional adoption of existing observations

```powershell
python -m experiments.paper.reposting.history import-legacy --source PILOT --study DATASET --concurrency 6
```

The adopted production dataset is `E:/ResearchData/ehk/reposting/history/20261204/formal`; its analysis and figures are in `analysis/` and `figures/`. The read-only pilot source is `E:/ResearchData/ehk/exploratory/20261203/structure-m9-history-sbp-pilot`.

`prepare` never simulates. `import-legacy` authenticates the two original study identities, every task/request/measurement receipt, actual initialization certificates and native-history identities. `--verify-raw` additionally rehashes all large gzip histories; by default the producer SHA, existence and size are retained with this validation strength explicitly recorded. Original studies, producer versions and source hashes are never rewritten as current producers. The raw format is gzip JSONL, **not** an SMP native checkpoint.

## SQLite and recovery

`study.sqlite` is the canonical typed, pickle-free `common.storage.documents` collection. Each complete run preserves its scalar summary, float64 adaptive indices, int64 endpoint degrees, raw reference and producer provenance. Run and completion documents commit together in one SQLite transaction. Original simulation/measurement timings are unchanged. Original gzip and JSON data stay read-only; analysis does not need those locations or the paper-artifact code after import.

Reimport validates sources and reuses committed observations. `--limit N` counts missing tasks, not the first N cached names. Changed source records, task coordinates, fixtures or scientific plans are rejected. Expanding the grid or repeat count needs a new frozen dataset, rather than editing this plan.

To execute missing tasks:

```powershell
python -m experiments.paper.reposting.history run --study DATASET `
  --micro-root D:/Research/social-media-models --policy OpinionM9 --concurrency 6
```

Completed imported tasks are reused before building/accessing a runtime. New work uses `ehk.micro.history`, linking the real SMP model without copied dynamics or recommendation algorithms. The common lifecycle supplies journals, cache-aware progress, elapsed time and workload-aware ETA. SQLite has one parent-process owner; isolated native/measurement tasks allow cancellation to clean up their descendants. A completed native history can be reused if only its measurement was interrupted.

Before filling missing observations, the workflow freezes and authenticates the actual SMP production-source hashes and measurement contract against stored producers. Shared canonical metric/numerics/observable/AUC source identities retain their meaning across the transport relocation. A different transport binary is allowed; mixing scientific source or numerical-protocol versions is rejected. Fully cached runs check internal stored consistency without requiring current Go sources, the current measurement adapter or raw files.

The bounded `smoke` profile has 64 agents, one alpha/q point, `p=.5`, all six policy/kh conditions, one block and 32 updates. Use a new directory with `prepare --profile smoke`, then `run`. It validates execution and recovery; one block cannot supply the publication's six-block confidence intervals.

## Analysis and paper figure

Four canonical observables are successful-rewiring count, mean event step divided by activity time, subjective-index AUC over normalized activity time `[0,1]`, and terminal directed transitive two-path closures. Activity time uses the existing `.98`/`.75` rule. Smaller normalized time need not mean earlier absolute events. All runs enter the comparisons without outcome-Iw filtering.

`analyze` reads SQLite only, applying `common.statistics.student_t_mean_interval` to block means, and exports a portable SQLite document analysis plus authenticated CSV. Estimation and rendering have separate identities: `plot` reads authenticated tables only, requires neither Go nor raw trajectories, and performs no estimation. CI are unadjusted 95% Student intervals, unlike the older Figure 5 population-SD bars. The historical 5,183-run Opinion reference is not pooled into this current dataset; it remains separate historical evidence.

Three candidates are placed under `figures/candidates`: four raw-mean point-line panels, grouped raw-mean bars, and four paired Op-minus-St heatmaps. The root contains only one selected `f_history_reposting.pdf` with PNG/caption. Candidate selection changes rendering, not estimators; the plot receipt binds exact tables, displayed numbers, axes and source identity. Manuscript placement is separate editorial integration.

The selected publication layout is the **paired difference heatmap**: columns are repost probabilities and rows are history lengths, with one panel for each observable. Each cell shows OpinionM9 minus StructureM9 and its six-block CI; red means a positive difference. Use `--layout rawline` or `--layout groupedbar` to select another candidate, or `--no-candidates` to render just the selected layout. Every default rerender selects the same publication heatmap.

## Validation

`tests/test_history_reposting.py` checks immutable identity, precise array/float round trips, atomic completion, interrupted import/reuse, tampering and missing records, and reading without old runtime/artifact code. Explicit corpus check:

```powershell
python tests/test_history_reposting.py --source-campaign PILOT --dataset DATASET
```

All 1,728 adopted summaries and both saved arrays matched the originals exactly, with source metadata unchanged and zero native runs started. The public native transport was independently compared with the frozen producer on St/Op and all three history lengths: initial state/RNG, every float64 opinion update and successful-rewiring ledger matched. Only bounded smoke simulations validated the new execution path.
