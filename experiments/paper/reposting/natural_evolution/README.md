# Six-point bridge dynamics and Figure 4 d–f

This workflow measures **saved simulations**. It does not rerun the dynamics. The complete [source-only Figure 4 recipe](FROM_SOURCE.md) first generates and analyzes a new main scan, then measures this fixed six-point study and renders all panels. Its scientific design and interpretation are documented here and in [Figure 4](FIGURE4.md), within the model checkout. Go owns group detection, bridge qualification and lifecycle ledgers; `ehk.bridges` owns collection decoding and exact window statistics; `common.survival` owns weighted survival estimation. This study selects records, freezes their identities and windows, exports tables, and lays out figures. No paper-side Python implementation is imported.

| Scale | Influence region | Equal numerical parameters | Rewiring region |
|---|---|---|---|
| Slower | alpha=.03, q=.01 | alpha=.03, q=.03 | alpha=.03, q=.1 |
| Faster | alpha=.1, q=.03 | alpha=.1, q=.1 | alpha=.1, q=.3 |

`six_point` uses all **sim0..sim11** original repeat IDs from one selected batch, both M9 recommenders, p=0/.1/.25/.5, history=0, N=500 and epsilon=.45: **576 records**. The default batch is `data2`; it is a source choice, not a measurement requirement. The earlier draft's sim1..sim12 was a numbering error, corrected after checking the source directory; neither the six points nor the number of repeats changed. `smoke` uses the same six points, both policies, p=0/.5 and sim0: 24 records, observed through at most native step 512. A smoke is integration evidence, not the completed formal experiment. Equal repeat IDs do not certify paired initial conditions or random streams.

## Historical outputs after module relocation

The already published per-run statistics and analysis bundle remain available for authenticated offline reading and plotting. Frozen source-map keys retain their original `experiments/paper/bridge_dynamics/...` names and hashes; supported readers authenticate that bounded producer contract without relabeling it. Changing the current collector source means an old collection cannot automatically resume under this checkout. For fresh collection, prepare a new study and executable/source binding against the actual mounted raw root. A new estimator analysis uses a separate output; no frozen source manifest is rewritten.

## Existing data2 collection on this machine

`E:/ResearchData/ehk/original/20261129/bridge-six-point-v3` is prepared with the configurable-source entry point. It explicitly freezes `dataset=data2` and the resolved source directory/database keys. Its 576 fixed slots contain 575 authenticated sources and one unavailable primary reference: `data2/s_grad_sim4_rw4_dc4_rt2_op0` (alpha=.1, q=.1, p=.25, OpinionM9). The physical run exists, but the adopted primary database has no completed certification for it. It is not replaced by another repeat or batch, and no I_w or bridge result is invented.

The user subsequently completed `bridge-six-point-v2`: **575 native measurements and one recorded exclusion**. Its manifest and collections remain usable for offline statistics; they do not need reacquisition under v3. Its initial full analysis completed all 576 per-run grids, then failed during box aggregation. Aggregation has since been recovered without repeating those calculations. The complete published tables are in `bridge-six-point-v2/analysis-recovered-20261129`, and the 21 PNG/PDF/SVG exports are in `bridge-six-point-v2/figures-recovered-20261129`. The superseded failed database in `analysis/` was removed after verification; its manifest and source hashes remain as provenance. Plotting and subsequent statistical reuse need only the complete published analysis bundle. The v3 study remains a metadata-only alternative for a new acquisition.

To recompute aggregation from the complete published per-run statistics, use a new output:

```powershell
Set-Location 'D:/Research/extended-hk-model'
$BridgePython = 'D:/Research/extended-hk-model/.venv/Scripts/python.exe'
$BridgeStudy = 'E:/ResearchData/ehk/original/20261129/bridge-six-point-v2'
$BridgeAnalysis = "$BridgeStudy/analysis-reused-new"
& $BridgePython -m experiments.paper.reposting.natural_evolution analyze `
  --study $BridgeStudy --output $BridgeAnalysis --allow-unavailable `
  --reuse-statistics "$BridgeStudy/analysis-recovered-20261129"
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed or measurable records remain missing' }
& $BridgePython -m experiments.paper.reposting.natural_evolution plot `
  --analysis $BridgeAnalysis --output "$BridgeStudy/figures-reused-new"
```

The diagnostic `plot` command exports `bridge_stock`, `qualification_turnover`, `continuous_qualification`, their `_by_cell` grids, and the combined `bridge_dynamics` figure as PDF/PNG/SVG files. The separate [publication renderer](FIGURE4.md) writes `cluster_and_retweet_revised` and `bridge_dynamics_by_policy`.

For collection, `--skip-unavailable` acknowledges only immutable preparation failures and starts no native measurement for them. `--allow-unavailable` accepts only the matching recorded exclusion in the analysis. Neither option suppresses newly missing records, changed inputs, runtime errors or mismatched evidence. Figures and tables retain selected/measured/unavailable counts and NA. Without these explicit flags, the incomplete source design is rejected.

## Preparing a new study

Run from the model checkout with its installed environment and local Go. Choose the actual archive root, primary database and completed analysis explicitly; these paths/identity are required. Only the batch label defaults to data2. Source location and database identity are independent:

| Option | Meaning and default |
|---|---|
| `--dataset` | Batch label and task-ID prefix; default `data2` |
| `--data-root` | Explicit archive parent; runs at `<root>/<dataset>/run`; choose this or `--run-root` |
| `--run-root` | Alternative directory directly containing saved runs; mutually exclusive with `--data-root` |
| `--primary-database` / `--analysis-id` | Required SQLite file and completed-analysis identity to authenticate |
| `--source-origin` | Exact primary-record origin; default `original-<dataset>` |
| `--primary-namespace` | Document namespace; default `ehk-paper-statistics-v3` |

For example, set `$ArchiveRoot`, `$PrimaryDatabase` and `$PrimaryAnalysisId` to the actual mounted source and matching completed analysis, then select another batch. The historical F drive is not assumed to be the current archive:

```powershell
& $BridgePython -m experiments.paper.reposting.natural_evolution prepare `
  --profile six_point --study 'E:/ResearchData/ehk/bridge-data3-new' `
  --dataset data3 --data-root $ArchiveRoot `
  --primary-database $PrimaryDatabase --analysis-id $PrimaryAnalysisId
```

For a differently located archive and matching primary database:

```powershell
& $BridgePython -m experiments.paper.reposting.natural_evolution prepare `
  --profile six_point --study 'E:/ResearchData/ehk/bridge-custom-new' `
  --dataset batch-a --run-root 'G:/saved-model-runs' `
  --primary-database 'G:/statistics/stats-v3.sqlite' `
  --analysis-id '<completed-analysis-id>' --source-origin '<exact-database-origin>'
```

`dataset` is a safe single-component label; it need not be data1/data2/data3. Origins may contain paths or punctuation and are not inferred by searching other sources. Origin, analysis ID and namespace have surrounding whitespace trimmed; blank values are rejected. The selected source must still use the saved-run format, run-name/parameter grid and completed pathway protocol of this study. Changing location or batch does not relax scientific certification or replace missing slots. The resolved source selection is frozen even when authentication fails; `collect --resume` uses that manifest and accepts no source overrides.

Use `--micro-root` when the Go checkout lives elsewhere. Preparation reads metadata, completion and endpoint snapshots plus bulk-file stats; it does not read opinion trajectories or collect bridge histories. It builds/authenticates the probe, freezes the scientific options and creates no native measurement tasks until `collect`.

```powershell
Set-Location 'D:/Research/extended-hk-model'
$BridgePython = 'D:/Research/extended-hk-model/.venv/Scripts/python.exe'
$BridgeStudy = '<new-study-directory>'
$ArchiveRoot = '<actual-mounted-archive-parent>'
$PrimaryDatabase = '<actual-stats-v3.sqlite>'
$PrimaryAnalysisId = '<completed-analysis-id>'

& $BridgePython -m experiments.paper.reposting.natural_evolution prepare `
  --profile six_point --study $BridgeStudy --dataset data2 `
  --data-root $ArchiveRoot --primary-database $PrimaryDatabase --analysis-id $PrimaryAnalysisId
if ($LASTEXITCODE -ne 0) { throw 'Bridge preparation failed; inspect preparation.json' }

# Only this command starts bridge measurement of the saved records.
& $BridgePython -m experiments.paper.reposting.natural_evolution collect `
  --study $BridgeStudy --concurrency 4 --resume
if ($LASTEXITCODE -ne 0) { throw 'Collection incomplete; inspect status and resume' }

& $BridgePython -m experiments.paper.reposting.natural_evolution analyze `
  --study $BridgeStudy --output "$BridgeStudy/analysis"
& $BridgePython -m experiments.paper.reposting.natural_evolution plot `
  --analysis "$BridgeStudy/analysis" --output "$BridgeStudy/figures"
```

Preparation refuses to overwrite a frozen study. After an interruption, skip `prepare` and use `status` followed by the same `collect --resume` command. `collect --limit N` measures at most N currently missing/retryable tasks; a second resume advances past authenticated completions. `status` checks completion and metadata identities without hashing all large payloads; add `--verify-payloads --verify-sources` for the full SQLite and source check. Collection resume always authenticates completed payloads before skipping them. Changed selection, source identities, measurement code, native options, probe or bindings require a new study. Analysis has a separate estimator/source identity: changed estimators or rendering do not force remeasurement, but a changed analysis needs a new analysis directory.

`analyze` reports five separate phases to **stderr**: completion authentication, per-simulation statistics, grouped summaries and indexes, CSV export, and final file hashing. Each phase has its own progress and ETA; a CSV table or a hashed file is a unit of that phase, not a simulation. The shared `common` reporter prints a heartbeat every 10 seconds during long units and throttles intervening updates. Estimates are pending or rough when there are too few comparable completed units; they are not estimates of the remaining whole workflow. Measured simulations and missing/unavailable records have separate cost groups. Writing an NA record is completed analysis work. By default, an existing native completion does not constitute a cached statistical result: analysis recomputes its derived tables. Explicit `--reuse-statistics` instead imports validated, complete per-run tables and recomputes their aggregation and exports. CLI stdout remains the final JSON receipt, so it can be redirected or parsed independently of progress messages. These phases read the saved native collections and do not start new collection or source simulations.

Collection and analysis use the same shared ETA implementation. It learns successful service times, excluding cache/failure/deferred latency; combines recent and bounded historical means; uses declared cost groups when available; and requires at least three consistent cycles before forecasting recurring fast/slow phases. After four successful timing samples, an unseen or evicted group borrows the nearest supported tuple parent or global prior and explicitly reports imputed costs. Remaining jobs are assigned to worker slots, so a final long job is not divided by idle workers. Active jobs first borrow comparable empirical tails; beyond all timing support, a labelled age-based heuristic keeps a positive, updating estimate. These are rough operational estimates, not confidence bounds. Genuine cold starts remain pending. Batch starts with unknown queue wait use a separate rough throughput estimate. An unseen slow class can still take longer than its borrowed prior predicts.

For a bounded integration run, substitute `--profile smoke` and a **new** study directory. Full-result analysis refuses incomplete coverage unless `--preliminary` is explicit; preliminary tables retain selected missing and failed records as unavailable, never measured zero.

## Window and measurement contract

* The first original union epoch is selected, including a zero-length epoch. No later, longer, more active or more favourable episode replaces it.
* Main H=128 native rounds after that epoch opens; H=64/256 and the original absolute [0,128] window are sensitivities. Short domains remain censored; no global minimum window or complete-window filtering is applied.
* Bounded acquisition first locates the first union and pair domains using summary-only U prefixes, then stores only the lifecycle prefix needed for all fixed windows, with one closure-lookahead frame. Probe limits, the selected first epoch and the final collection horizon are authenticated in a discovery certificate. A late or absent first domain extends the search to the original source end; a smoke never extends past its explicit cap. This does not thin observation or substitute a different domain. The original source terminal is retained. Legacy readers can still decompress whole accumulated-state files and scan source event tables before filtering. Discovery and final collection repeat those fixed costs: fewer retained frames do not guarantee shorter wall time.
* `StopAtContact=false` is the main protocol; contact is a marker. For the contact-stop sensitivity, prepare a separate study with `--stop-at-contact`. Its data are never mixed into the main study.
* Collection selects U/O/P/S, union and pair scopes, and only summaries, dense aggregate series and holder episodes. Side O/P/S ledgers are enabled; U has no independent side lifecycle. Unrequested or unsupported channels are NA.

**d** is active holder-rounds / observed union rounds. Unknown exposure yields bounds and NA for the complete-count estimate. **e** is loss / active exposure and regeneration / seen-inactive exposure, each per 1,000 appropriate holder-rounds. Their denominators differ; they are not a net-flow subtraction. Total frequency per 1,000 observed rounds and first formations are supplementary.

**f** is a per-simulation, holder-balanced KM restricted mean continuous qualification length through 16 rounds (tau=8/32 sensitivities). A holder's known-onset episodes share one unit of weight. Initial-present/unknown-recovery segments have unknown onsets and are reported separately as residual survival. Unknown, epoch termination and observation limits censor; only observed known qualification loss is failure. No last observed loss is declared permanent. Unsupported tails are NA, with finite-cohort lower/upper bounds; they are never extended flat to tau. Group-related censoring may be informative, so the KM working assumption and censoring composition remain explicit.

Each channel has its own known-onset cohort. The O/P contrasts pair simulations, not individual episodes or entry cohorts. Thus the aggregate U restricted mean can be lower than both O and P even though U contains them at every observed holder/time: long U spells may be initial-present and excluded from its known-onset cohort while later O or P entries are included. Use the exported cohort sizes and residual-survival strata; do not infer a pointwise lifetime ordering from these differently selected averages.

O/P share the same simulations, reference domain, windows and estimators; U is retained as the primary ledger, S/pair/side and entry-class results supplement it. Compatibility is an opportunity, not measured delivery or causal influence. Completed I_w<.6 / >=.6 labels remain descriptive; no outcome-stable path selection or shared-initial-state claim is introduced.

## Portable outputs and checks

`study.json` binds the exact selection, primary references, options, probe, binding and collection sources. `runs/<id>/results.sqlite` is native scientific data; `metadata.json` and `completion.json` authenticate it. Partial native outputs are preserved under `retired_attempts/`; a completed native output can be authenticated and adopted after an interrupted Python publication. Source data are read-only, and output aliases or source/output overlap are rejected before writing.

`--reuse-statistics <analysis-directory>` preserves the source directory and requires a disjoint output. It verifies the frozen study, native-completion snapshot, numeric producer compatibility and complete unique per-run grids, then copies a read-only SQLite snapshot and records its manifest/database hashes. Incomplete grids or changed inputs are rejected. Unpublished local tables from the supported earlier producer are identified explicitly as recovery input, rather than presented as an already authenticated final export. This avoids repeating per-simulation calculations after an aggregation failure.

`analyze` streams per-run metrics and coverage, O/P contrasts, censoring and survival curves, per-cell boxes, equal-cell mixtures and an analysis SQLite snapshot with ordinary row tables; no table is stored as one giant JSON value. This is derived schema 2; earlier document-table exports need recomputation into a new analysis directory. Grouping and portable exports use bounded cursors, and the renderer queries only the requested scope/window slice. Every box uses simulation summaries, not independent holders or episodes. Equal-cell boxes are NA when a required cell lacks support; missing cells never silently change the mixture. Counts, unestimable tails and selected sample sizes remain visible. `plot` reads only authenticated derived tables; it needs neither raw sources nor a probe. It creates d/e/f, their 2-policy combined layout and per-cell supplements in PNG/PDF/SVG.

Run the focused checks without research-volume access:

```powershell
& $BridgePython -m pytest -q tests/test_bridge_dynamics_library.py `
  tests/test_bridge_dynamics_design.py tests/test_bridge_dynamics_prefix.py `
  tests/experiments/test_bridge_dynamics_analysis.py tests/unit/test_row_tables.py
```

Generated studies, executables, native SQLite payloads and figures stay outside Git. Source, fixed designs, tests and documentation are versioned.

The [Figure 4 entry point](FIGURE4.md) combines the maintained bridge schematic (a), pooled O/P stock and continuous qualification (b,c), and terminal composition from the original-paper statistics (d). Bridge lines show medians with Q1–Q3 bars; the separate 2×3 supplement retains U/O/P with OpinionM9 above StructureM9. The former six-panel layout is retained for reproduction. These displays reuse the existing per-run summaries, with no reacquisition.
