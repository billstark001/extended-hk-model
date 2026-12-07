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
python -m experiments.paper.reposting.history plot --analysis ANALYSIS --output FIGURES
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

The publication observables are successful-rewiring count, absolute mean rewiring-event step, mean event step divided by activity time, first attainment of `I_s=.8`, and terminal directed transitive two-path closures. Activity time retains the existing `.98`/`.75` rule; smaller normalized event time need not mean earlier absolute events. Panels (a,b,c,e) retain all runs. Panel (d) selects recorded terminal KDE opinion-peak count at least two and reports raw first-attainment steps among those observed to reach `.8`; no panel filters or groups by the post-treatment pathway index.

Panel (d) is computed directly from each authenticated run's saved adaptive `indices` array (`step, ip, is_index, ih`). The shared `ehk.analysis.trajectories.first_threshold_attainment` finds the first sampled upcrossing and linearly interpolates its two adjacent saved values; initial attainment is time zero. A run without observed attainment has no assigned time and is not filled with its terminal step. Saved scalar AUC is retained as historical producer content but is not a publication panel or an alias for this new metric.

`analyze` reads SQLite only, applying `common.statistics.student_t_mean_interval` to block means, and exports a portable SQLite document analysis plus authenticated CSV. Panel (d) first averages the eligible observed attainers within each initial-state block, then averages the six block means with equal block weight; it is not a pooled trajectory mean. `attainment_seed_blocks.csv` records total, eligible, reached, unreached and excluded counts for every condition/block. The additional mean table repeats condition-level coverage and the actual number of populated blocks. If a block has no eligible attainer, analysis exports missing confidence limits and actual `n_blocks`; `plot` leaves that condition blank in panel (d), including any finite incomplete-block mean, and breaks the connecting line at its categorical position. Other panels retain their complete six-block estimates. Inspect these coverage tables before plotting. Conditional panel-(d) means are not added to paired policy/history contrasts, because outcome selection can differ between treatments.

Estimation and rendering have separate identities: `plot` reads authenticated tables only, requires neither Go nor raw trajectories, and performs no estimation. CI remain unadjusted 95% Student intervals, unlike the main Figure 5 population-SD bars. The historical 5,183-run Opinion reference is not pooled into this current dataset; it remains separate historical evidence.

`plot` reads only authenticated `means.csv` (72 rows for rewiring count, normalized event time and closed triads), `means_additional.csv` (48 rows for absolute mean event step and `first_attainment_is_0p8`), and their schema-3 `analysis_receipt.json`. It writes the single publication figure `history_reposting.pdf`, its 300-dpi PNG, a standalone English caption and `plot_receipt.json`. It does not read policy-contrast tables or calculate estimates. An old AUC table/receipt is rejected with instructions to rerun `analyze`; editing column names or reusing the old confidence limits is not a migration.

The figure has three columns and two rows: (a) rewiring count, (b) absolute mean rewiring-event step and (c) normalized mean event step above; (d) raw first attainment of `I_s=.8`, (e) closed triads and the shared legend below. Panels (b,c) align with main Figure 5 (b,c). The five panel vertical titles are `Rewiring events ($10^3$)`, `Mean event step`, `Mean event step / $t_a$`, `Time to $I_s=0.8$ (steps)`, and `Closed triads ($10^4$)`, respectively. Repost probabilities `0,.1,.25,.5` use equally spaced categorical positions. Colors identify policy; markers and line styles identify history length. Points are block means and error bars are six-block 95% confidence intervals. Both raw-time panels (b,d) use logarithmic axes when all displayed CI lower limits are positive; otherwise symmetric-log axes preserve every displayed limit, including negative values. A panel with no complete conditions uses an empty linear axis. Panels (a,c,e) use linear axes. The compact 11-by-5-inch layout reduces outer padding, row spacing and legend line spacing while retaining readable font sizes and every confidence limit; the legend stays in the lower-right cell. It uses the common serif/Computer Modern style. The receipt retains authenticated table hashes, displayed values and intervals, panel-(d) coverage, horizontal offsets, scales and axis limits. Omitted panel-(d) positions have `displayed=false` and null values; `attainment_coverage` and the caption enumerate their conditions and counts. Source numerical identities encode missing statistics as null, while the source file hashes authenticate the exact original CSV bytes. Manuscript placement is separate editorial integration.

### Handoff for the next rendering machine

This revision changes code only; no new history/reposting figure was rendered on the machine without the study data. With the existing `DATASET/study.sqlite`, regenerate derived tables into a new analysis directory and inspect coverage before drawing:

```powershell
python -m experiments.paper.reposting.history analyze --study DATASET --output ANALYSIS_V3
```

Check `analysis_receipt.json` has `schema=3` and `attainment.metric="first_attainment_is_0p8"`. Inspect `attainment_seed_blocks.csv`, `attainment.complete_blocks`, and the `n_eligible/n_reached/n_unreached/n_blocks` fields of `means_additional.csv`. The complete 24-condition grid and count relationships remain required; missing statistics are allowed only for incomplete panel-(d) conditions. The later rendering agent can run with incomplete coverage, which is explicitly disclosed rather than displayed as a six-block interval:

```powershell
python -m experiments.paper.reposting.history plot --analysis ANALYSIS_V3 --output FIGURES_V3
```

Neither command requires the paper repository or its artifacts. No new simulation or raw-history remeasurement is needed when the authenticated SQLite records already contain terminal peak counts and the saved adaptive index series.

## Validation

`tests/test_history_reposting.py` checks immutable identity, precise array/float round trips, atomic completion, interrupted import/reuse, tampering and missing records, and reading without old runtime/artifact code. Explicit corpus check:

```powershell
python tests/test_history_reposting.py --source-campaign PILOT --dataset DATASET
```

All 1,728 adopted summaries and both saved arrays matched the originals exactly, with source metadata unchanged and zero native runs started. The public native transport was independently compared with the frozen producer on St/Op and all three history lengths: initial state/RNG, every float64 opinion update and successful-rewiring ledger matched. Only bounded smoke simulations validated the new execution path.
