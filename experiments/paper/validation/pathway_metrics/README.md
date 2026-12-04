# Pathway metrics: continuous tendencies and P/E observations

Read-only full-scan threshold, historical-pilot and Figure 5 entry points and complete execution commands are documented in [AUDITS.md](AUDITS.md). Their paper-side copies have been removed; the paper retains compact evidence.

## Render the frozen paper cutoff table

`table` exports `tables/t_pathway_cutoffs.tex` from explicitly supplied scientific summary
exports and their original provenance receipts. It selects the zero-history reference from
the frozen data2/data3 analysis (12,285 runs), the complete 512-run diagnostic, and its four
disjoint repost strata at `alpha=q` (32 runs per algorithm). The five displayed cutoffs are
`.50,.55,.60,.65,.70`; no new KDE, trajectory integration or simulation runs. A new study's
results are not substituted for this frozen paper comparison.

```sh
python -m experiments.paper.validation.pathway_metrics.table \
  --reference-cutoffs /path/to/ehk_iw_threshold_20261128/cutoffs.csv \
  --reference-provenance /path/to/ehk_iw_threshold_20261128/provenance.csv \
  --diagnostic-thresholds /path/to/ehk_iw_threshold_20261128/complete512_thresholds.csv \
  --diagnostic-provenance /path/to/ehk_iw_threshold_20261128/complete512_provenance.csv \
  --output /path/to/report
```

All four inputs are required; there is no source discovery or alternate-data fallback. The
reference analysis ID, diagnostic report and snapshot IDs, cohort sizes, unique cutoff rows,
stratum coverage, and count/fraction consistency are checked before the shared
`common.io.latex.write_tabular` writes the bare booktabs table. The manuscript owns the float,
caption and label. These CSVs are display inputs, not continuation caches or extra observations.
When re-exporting the original diagnostic SQLite with `report export`, explicitly supply its
`thresholds.csv` and `provenance.csv` instead of the renamed paper exhibits; they retain the
same frozen report identity. The original source commands are documented below and in
[AUDITS.md](AUDITS.md).

This experiment compares the recorded continuous `I_w` pathway tendency with independent P/E observations on the same saved trajectories. PbS/SbP are tendency labels; `I_w = 0.6` is a working split. P/E first-observed threshold order is a separate diagnostic, not classification ground truth.

| Module | Responsibility |
| --- | --- |
| `collection.py` | Authenticate saved histories, replay graphs, evaluate the existing native P/E core, and commit one result per task. |
| `study.py` | Freeze the design, authenticate relocation, inspect actual receipts, and explicitly resume all or a selected batch. |
| `report.py` | Read a consistent SQLite snapshot, commit aggregate tables to a separate SQLite database, then export CSV, vector PDF, PNG and a caption. |

No command reruns the original simulations or recalculates primary `I_w`. Preparation, migration, status, plans and reporting never start measurement.

Primary-statistics readers accept repeated `--database PATH` arguments, or `EHK_STATS_DATABASES` as a JSON array of paths when no explicit input is given. Each input stays read-only; references and audit provenance retain its actual path. Selection, analysis identities and the audits' frozen scientific scopes still apply. Repeating a run across inputs is an error.

New comparison studies use schema 2 and freeze `primary_databases` as an array, including a single input. Schema-1 study manifests are explicitly rejected. The collector's source hash has changed with multi-database support: historical measurement receipts remain untouched, but an old study cannot resume under this collector. Use a new study directory and protocol. Existing derived-report `export --database` and the pilot/comparison output databases remain single files.

## Generate a fresh complete 512-path cohort

No archived `frozen-selection.json` is needed. Generate and measure a new `main_scan` using the [reproduction guide](../../../../docs/paper-reproduction.md). Its canonical source design has eight alpha values, eight q values, four p values and both history-0 algorithms. Select one declared repeat (default 0) per cell before inspecting outcomes:

```powershell
python -m experiments.paper.validation.pathway_metrics.selection --origin NEW_ORIGIN --analysis-id NEW_ANALYSIS_ID --output EXTERNAL/selection.json
python -m experiments.paper.validation.pathway_metrics.study prepare --study EXTERNAL/study --database PRIMARY.sqlite --analysis-id NEW_ANALYSIS_ID --selection EXTERNAL/selection.json --comparison-database EXTERNAL/observations.sqlite --probe SMP_PROBE
python -m experiments.paper.validation.pathway_metrics.study collect --study EXTERNAL/study --resume --concurrency 4
python -m experiments.paper.validation.pathway_metrics.report analyze --study EXTERNAL/study --output EXTERNAL/report
```

`NEW_ORIGIN` and `NEW_ANALYSIS_ID` identify the actual newly measured primary statistics. The selection generator reads no statistics, raw data or paper artifact. It freezes all 512 source-defined task names; `--replicate` explicitly chooses another declared repeat, without a best-result selection. The resulting `comparison.pdf` is a fresh repetition of the threshold-audit design, with its actual data and collector identities. Existing frozen observations keep their own identity and remain readable through the historical routes below.

## Existing design and saved results

The fixed design contains 512 runs: `8 alpha × 8 q × 4 p × 2 algorithms`, `k_h=0`, historical repeat ID 2. A parameter-cell checkerboard assigns data2 or data3, with both algorithms in a cell using the same source. The source batches contribute 256 runs each. Equal repeat IDs do not establish shared seeds or paired initialization.

The historical design subsequently reached **512 complete, zero missing or failed**, with 154,115 P/E observations and 4,945 saved-graph replay checks. Its completed report is `E:/ResearchData/ehk/original/20261128/pathway_metrics/report-complete/analysis.sqlite`, report ID `060e392dd4928e94f3e43128b31a56f122ccdd7b9bf4059a195af6b29d219cef`. The earlier 100/120-run reports remain dated partial snapshots; the 120-run snapshot contained 81,416 observations. The historical 32-run pilot remains separate. None of these historical runs gains corrected-rule or paired-seed provenance from the later source migration.

## Verification on 2026-12-01

`smoke` selects three nonrectangular parameter cells, p=.1 and both M9 policies at history 0 from the completed new main-scan smoke. It authenticates six saved raw records, measures native P/E, verifies every saved graph, and produces a complete selected-cohort SQLite report and PDF/PNG. Its selection explicitly records `design.cells`; it is not interpreted as an alpha-by-q Cartesian scan.

```powershell
python -m experiments.paper.validation.pathway_metrics.smoke `
  --main-scan E:/ResearchData/ehk/original/20261201/main-scan-smoke `
  --output E:/ResearchData/ehk/validation/20261201/pathway-metrics/native-comparison-v2 `
  --probe E:/ResearchData/ehk/validation/20261201/runtime/smp-probe-864f6bb.exe --concurrency 3 `
  --observations E:/ResearchData/ehk/validation/20261201/pathway-metrics/native-comparison/observations.sqlite
```

The run completed 6/6 comparisons and 470 observations. The explicit `--observations` reuses the authenticated measurements from the initial attempt; omit it for a fresh standalone measurement. The first attempt's frozen selection lacked the report's required analysis ID and is retained for audit.

The read-only threshold audit, recovered 32-run pilot, legacy-statistics audit, Figure 5 cutoff audit and complete-512 reexport also ran under `E:/ResearchData/ehk/validation/20261201/pathway-metrics/`. Sixteen scientific CSVs matched the frozen exhibits numerically (15 byte-identical). One actual F-drive trajectory was remeasured independently: all ten checked scalar/trajectory fields matched the adopted primary result. Audit receipts retain historical producer hashes while strictly checking the scalar integration sources that are actually executed. No source arrays or historical receipts are rewritten.

Data remain outside Git:

- Primary statistics: `E:/ResearchData/ehk/original/20261127/primary/stats-v3.sqlite`.
- Existing P/E observations: `E:/ResearchData/ehk/original/20261128/iw-pe-comparison/analysis.sqlite`.
- Original stopped study: `E:/ResearchData/ehk/original/20261128/iw-pe-comparison/study`.
- Current experiment directory: `E:/ResearchData/ehk/original/20261128/pathway_metrics`.

## Historical schema-1 directory relocation

The collector was originally moved byte-for-byte from `pathway_index/cutoff_validation.py` to `pathway_metrics/collection.py`. Its SHA256 at that relocation was `cb3d139edb25e08b8497ce7ff699f16f3d9f9def7a2d6de4e02dbbf473f3bd2c`. The source-map path changes the implementation protocol identity. The explicit `migrate` command proves this is the only protocol difference and records that certificate. Completed tasks retain their original `f98de1...` execution identities and exact result keys; unfinished tasks bind to the relocated collector. They are completed and unfinished portions of the same scientific design. Existing observation documents are neither copied nor rewritten.

The old Python entry points have been removed. There are no automatic fallback readers or compatibility aliases. A local `.gitattributes` keeps experiment Python sources in LF form so Git checkout does not change their byte hashes.

## Archived commands for the original collector

These commands document the original schema-1 collector and its stopped study. They require that recorded implementation; the current schema-2 collector rejects those manifests and does not treat its changed source as a relocation.

```powershell
Set-Location D:/Research/extended-hk-model
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$PathwayPython = 'D:/Research/extended-hk-model/.venv/Scripts/python.exe'
$PathwayRoot = 'E:/ResearchData/ehk/original/20261128/pathway_metrics'
$PathwayStudy = "$PathwayRoot/study"
$PathwayOldStudy = 'E:/ResearchData/ehk/original/20261128/iw-pe-comparison/study'

& $PathwayPython -m experiments.paper.validation.pathway_metrics.study migrate `
  --from-study $PathwayOldStudy --study $PathwayStudy

& $PathwayPython -m experiments.paper.validation.pathway_metrics.study status `
  --study $PathwayStudy

& $PathwayPython -m experiments.paper.validation.pathway_metrics.study collect `
  --study $PathwayStudy --plan-only --concurrency 4

# Analyze the current 120-run snapshot without starting measurement.
& $PathwayPython -m experiments.paper.validation.pathway_metrics.report analyze `
  --study $PathwayStudy --output "$PathwayRoot/report-preliminary" --preliminary
```

The plan should show `complete=120`, `missing=392`, `would_measure=392`. Only the following explicit command starts the remaining measurement:

```powershell
& $PathwayPython -m experiments.paper.validation.pathway_metrics.study collect `
  --study $PathwayStudy --resume --concurrency 4

# Run after all 512 tasks have completed; incomplete coverage is rejected.
& $PathwayPython -m experiments.paper.validation.pathway_metrics.report analyze `
  --study $PathwayStudy --output "$PathwayRoot/report-complete"
```

After any interruption, inspect status and repeat the same resume command. Authenticated completions are skipped. `--limit N` bounds newly measured tasks. A study session lock prevents concurrent workflow executions, and only the parent process writes scientific receipts.

### Execute a named subset

A schema-1 selection JSON contains unique `tasks: [{"origin": "...", "name": "..."}, ...]`. Every identity must belong to the frozen design. Planning does not create execution files. Actual collection freezes the batch and hashes under `study/runtime/batches/`; the 512-task manifest stays fixed.

```powershell
$PathwayBatch = "$PathwayOldStudy/supplemental20.json"
& $PathwayPython -m experiments.paper.validation.pathway_metrics.study collect `
  --study $PathwayStudy --batch-selection $PathwayBatch --plan-only --concurrency 4

# This particular batch is already complete and should require zero new tasks.
# Use --resume instead of --plan-only only when executing an authorized batch.
```

## A new independent study

Use the current `prepare` command for a new design and schema-2 manifest. Repeat `--database` to bind additional primary statistics files. The selected `--analysis-id` remains explicit; adding an input does not expand the study tasks.

```powershell
& $PathwayPython -m experiments.paper.validation.pathway_metrics.study prepare `
  --study E:/ResearchData/ehk/original/NEW_STUDY `
  --database E:/ResearchData/ehk/original/20261127/primary/stats-v3.sqlite `
  --analysis-id e499b1ab5ff7ddc6480c5578127996e1945eecfd78af2f9a605f0fb7b93a267e `
  --selection E:/path/to/frozen-selection.json `
  --comparison-database E:/ResearchData/ehk/original/NEW_STUDY/observations.sqlite `
  --probe D:/Research/extended-hk-model/outputs/runtime/smp-probe-typed-20261127.exe
```

Study/selection JSON files are small frozen design inputs. Observations and analysis tables use the existing SQLite `DocumentStore`; CSVs are explicit exports, never normal-reader inputs or per-run caches. A committed receipt includes the exact primary reference, source identity, complete P/E observation grid, actual execution protocol and graph-replay verification. `status` counts these records, not stale aggregate run-status documents. Changed scientific inputs require a new authenticated study/protocol.

An existing derived analysis can be rendered without the source observations, raw histories or study directory. For example, re-export the retained 120-run analysis using the current figure style:

```powershell
& $PathwayPython -m experiments.paper.validation.pathway_metrics.report export `
  --database E:/ResearchData/ehk/original/20261128/iw-pe-comparison/report-stopped120/analysis.sqlite `
  --report-id f485dab7376755ba73d820b41131e0020b1249c9c256a3e080b4be9573bdbf93 `
  --output "$PathwayRoot/figures-120"
```

The export keeps the original analysis receipt and independently records the renderer source, shared plotting source and physical rendering parameters.

## Measurement and rendering

- `I_w` and its endpoint convention come from authenticated revision-6 primary
statistics. P/E are measured at completed steps `0,16,...,T`, including `T`.
- Existing Python event-header graph replay matches primary-statistics input.
Every saved graph must match the replay. Historical body actor discrepancies are recorded; original event databases are not modified.
- An event-database backup and performance index exist only in memory. At most
16 detached states are sent to one native JSONL probe per run. Process workers avoid Python graph-replay/encoding contention.
- Reports commit aggregate tables and provenance to their own `analysis.sqlite`
before export. `comparison.pdf` is vector output; `comparison.png` uses 300 dpi. `comparison_caption.txt` carries sample size, incomplete coverage and the min/quartile/median/max definition outside the figure.
- The two-panel figure is about 8 inches wide, using shared paper serif/CM
fonts, 12-point axis labels and 10-point ticks/annotations. It is intended for approximately `0.9\textwidth` across the manuscript's two columns.

Run the experiment's focused tests:

```powershell
& $PathwayPython -m pytest tests/experiments/pathway_metrics -q
```

## Original Figure 5 threshold comparison

`figure5` reads the separate primary statistics database directly and redraws the original eight-panel grouped-bar figure for completed `data2+data3`, `k_h=0`, under formal analysis `e499b1ab…`. It compares the working splits `I_w=0.6` and `0.7`, using the existing normalized event timing and the clipped piecewise-linear `I_s` AUC. It does not use the 512-run P/E comparison dataset; `report analyze/export` above remains responsible for that separate study.

From the model repository root, write explicit paper exhibits with:

```powershell
& $PathwayPython -m experiments.paper.mechanisms.network_structure.cutoff_audit `
  --database E:/ResearchData/ehk/original/20261127/primary/stats-v3.sqlite `
  --output D:/Research/extended-hk-model-paper/artifacts/ehk_figure5_threshold_20261128
```

`--output` is required. Use a different explicit directory for validation or another rendering; there is no default output inside the source package. The frozen cohort check expects 12,285 runs. Output includes both vector PDF and 300-dpi PNG figures, external captions, compact mean/SD and contrast CSVs, group counts/composition, threshold-direction changes, a Chinese `REPORT.md` and source/snapshot provenance. CSVs are generated exhibits rather than input caches; no per-run copy is exported. Neither simulation nor state metrics or `I_w` is recalculated. The earlier paper-side `analyze.py` copy is removed.
