# Main parameter scan and formal figures

## Current Figure 3 (six heatmaps)

Run `experiments.paper.main_scan.plot` from the model repository with the [SMP bindings](../../../docs/runtime-dependencies.md) available. It reads saved `gradation` statistics directly. The six panels need no first-step calibration, raw trajectories or manuscript checkout.

For the manuscript's three batches, replace the database and output paths below. The two SQLite files contain 36,854 available runs across three origins. The analysis IDs select the recorded measurements for these batches.

```sh
PYTHONPATH=src:/path/to/social-media-models .venv/bin/python -B -m experiments.paper.main_scan.plot \
  --database /path/to/data1/stats-v3.sqlite --database /path/to/primary/stats-v3.sqlite \
  --origin original-data1 --origin original-data2 --origin original-data3 \
  --analysis-id e499b1ab5ff7ddc6480c5578127996e1945eecfd78af2f9a605f0fb7b93a267e \
  --analysis-id 877fd174178964f17d50daa03bb075e82405ae38ed09496013cab5769abe9edd \
  --analysis-id e32a24899e6bb8f6c098bb1ad4fca71dcb31fde2af34a78fe0e76f390417094f \
  --history-scope original-design --output /path/to/figure3
```

Find `figures/grad_and_pol_trad_index.pdf` under the output root. Check `figures/grad_and_pol_trad_index_caption.txt` for the selected revisions, history composition and counts after filtering. The original counts are 12,288 for data1, 12,279 for data2 and 12,287 for data3. For a [fresh scan](../../../docs/fresh-reproduction.md), use the databases, origins and analysis IDs from your own `gradation` measurement.

Each cell fixes `(alpha, q)` and pools `p=0,.1,.25,.5`. The default `original-design` scope uses StructureM9 at `k_h=0` and pools OpinionM9 at `k_h=0,2,6`. Each qualifying finite observation receives equal weight, so a history or repost probability contributes in proportion to its observed count.

- Panels a–c show mean `I_w` over all terminal outcomes.
- Panels d–f show mean `TV(I_p)` over runs with one terminal KDE opinion peak.
- In each row the columns show StructureM9, OpinionM9 and OpinionM9 minus StructureM9. A missing cell stays blank.

For the auxiliary no-history comparison, `--history-scope zero` restricts both algorithms to `k_h=0` and writes to `zero/figures/`.

The [early-plateau analysis](activity_platform/README.md) in the text and Supplement S1.3 uses eight diagonal and eight antidiagonal parameter pairs at `k_h=0` and all four repost probabilities. The [fixed-window analysis](activity_platform/README.md#fixed-windows-through-update-128) uses the same activity records to compare specific update intervals, including `[64,128)`. These trajectory analyses are separate from the heatmap renderer.

## Historical Figure 3 (seven panels)

The earlier `experiments.paper.main_scan.figure3` command adds panel g to the heatmaps. It compares observed mean-`I_w=.6` contours at `p=0` with a shift predicted from the initial `R/V` ratio. Only this layout needs the external `summary.csv` from [`initial_activity.run --design default`](initial_activity/README.md). Choose a separate output directory because both renderers use the same figure basename.

All seven panels use the same history scope. The default is `original-design`. Bootstrap resampling for g preserves observed history counts within each algorithm/alpha/q/p cell. At initialization every agent has one original post under all three history settings. The following example uses the data1-only no-history subset.

```sh
PYTHONPATH=src:/path/to/social-media-models .venv/bin/python -B -m experiments.paper.main_scan.figure3 \
  --database /path/to/data1/stats-v3.sqlite --origin original-data1 \
  --history-scope zero \
  --calibration /data/initial-default/summary.csv \
  --output outputs/figure3_initial_activity_20261206
```

Repeat `--database` and `--origin` to include other authenticated batches when they are available. Protocols must agree, and duplicate run identities are rejected. The input databases must be consistent snapshots with no nonempty WAL. The reader uses immutable/read-only/query-only SQLite and projects scalar fields without decoding saved arrays. No original run or external drive is required.

The calibration CSV supplies the previously measured default ER/uniform one-step `h,m` means. Prediction is `q_O*=q_S*(h_S/m_S)/(h_O/m_O)`, not a fitted contour or a claim that `R/V=1` is a pathway boundary. Only the initial ratio is matched in panel g. `activity_contours.csv` retains unestimated statuses, bootstrap estimability and cell counts. `figure3_sources.json` records the DB and sidecar hashes before/after, calibration, numeric summaries and code hashes. New receipts declare `path_base: manifest-directory`: input, calibration and output references use the shared portable-path writer and resolve against that owner. Source-code hash keys are model-repository-relative. Consumers also read frozen legacy absolute references through the shared explicit relocation maps. Source authentication compares DB bytes and hashes after relocation; local mtime and sidecars remain part of the live read-only before/after check. Exports stay under the requested output directory; nothing is copied to paper assets. The data1 draft has 6,144 no-history runs (12 per fixed algorithm/alpha/q/p cell); it is not a three-batch redraw.

To reproduce the historical seven-panel comparison across all three batches, pass both databases and all three origins.

```sh
PYTHONPATH=src:/path/to/social-media-models .venv/bin/python -B -m experiments.paper.main_scan.figure3 \
  --database /path/to/data1/stats-v3.sqlite --database /path/to/primary/stats-v3.sqlite \
  --origin original-data1 --origin original-data2 --origin original-data3 \
  --history-scope original-design \
  --calibration /data/initial-default/summary.csv \
  --output outputs/figure3_pooled_history_20261207
```

This snapshot contains 36,854 available runs, including 18,429 runs with `k_h=0`. The earlier `outputs/figure3_full_scan_20261206` holds the three-batch zero-history comparison. Reproduce it with `--history-scope zero` and a separate output. The Figure 3 colorbars retain the manuscript asset's linear limits, ticks, decimal formatting and 256-level RGB tables, including its 8-bit rounding.

The [initial-activity package](initial_activity/README.md) also produces the 12-panel comparison and analytical alpha/q contours. [`activity_residuals`](activity_residuals/README.md) covers the historical data1 residual analysis and optional read-only raw-prefix checks.

`experiments.paper.main_scan.tv_boundaries` separately compares the quantity in panels d--f with the same initial-activity prediction. Pass the same databases and origins, plus `--figure3-output outputs/figure3_full_scan_20261206` and a separate `--output` directory. It draws mean `TV(I_p)=1,1.2,1.4` level sets for both algorithms and shifts the complete Structure level set by the initial q factor. It retains all branches in log-parameter coordinates and reports levels without a contour; it does not impose a monotone boundary on TV. Separate zero-history exports cover pooled repost probabilities and p=0 (the initial-activity baseline). This diagnostic does not replace any manuscript asset.

`experiments.paper.main_scan.tv_thresholds --contour-directory OUTPUT` selects candidate levels from those saved mean-TV tables. At fixed alpha it finds the largest adjacent-q finite difference divided by the true log10(q) spacing, selecting each algorithm separately. It reports both maximum absolute change and maximum decrease, retains the endpoint counts, and plots the selected slices above same-level observed/predicted contour comparisons. The candidates are descriptive grid selections, not fitted universal phase thresholds.

`experiments.paper.main_scan.tv_threshold_comparison --contour-directory OUTPUT` overlays each algorithm's contour at its own selected TV level, alongside the shifted Structure reference. It compares characteristic locations using algorithm-specific response levels; this differs from testing the initial activity prediction at a common TV level. The reference retains the Structure level and is labeled accordingly.

`experiments.paper.main_scan.tv_facets` redraws the 4-by-4 TV grid with rows Structure kh0 / Opinion kh0 / Opinion kh2 / Opinion kh6 and columns p=0/.1/.25/.5. It uses the same immutable scalar reader and single-terminal-peak filter as Figure 3d--f. Pass the two databases, three origins, `--figure3-output outputs/figure3_full_scan_20261206` and `--output DIRECTORY`. Exports include the manuscript's .5--2 scale, a 0--2 version matching the old facet image, and a sample-count grid. The compact cell table retains available and qualifying counts and untruncated mean/SD values. Recombining the declared history scope and p strata by their actual counts must recover all 128 TV cells in the selected Figure 3 reference.

## Bounded workflow verification

`python -m experiments.paper.main_scan.smoke` generates, measures and renders three declared `(alpha,q)` points: `(.03,.10),(.05,.05),(.10,.03)`. Repeat 0 covers all four repost probabilities and St0/Op0/Op2/Op6: 48 trajectories, each with 500 nodes and a maximum of 2048 steps. These are bounded execution checks; the original 12,288-task declaration and 20,000-step cap remain unchanged.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m experiments.paper.main_scan.smoke `
  --directory E:/ResearchData/ehk/original/20261201/main-scan-smoke `
  --smp-binary E:/ResearchData/ehk/validation/20261201/runtime/smp-864f6bb.exe --concurrency 4
```

On 2026-12-01 all 48 generation and measurement tasks completed and six PDF/PNG figure exports were produced. `selection.json` declares the bounded scope; `verification.json`, the native `.paper-runtime` plan/binding, raw histories and `statistics/stats-v3.sqlite` retain actual producer identities. Select a new directory when the frozen producer binding changes.

The `main_scan` generation profile owns the original `12 repeats × 8 alpha × 8 q × 4 p × 4 recommendation/history settings` design (12,288 runs). Its alpha/q axis is `.005,.01,.03,.05,.1,.3,.5,1`, p is `0,.1,.25,.5`, and settings are StructureM9 history 0 plus OpinionM9 history 0/2/6. Preview with `python -m experiments.paper.run main_scan --plan-only`; use a new `--run-dir` and the actual corrected executable for a new seeded run. New original-profile generation and the distinct saved-statistics mode `gradation` are explained in the [reproduction guide](../../../docs/paper-reproduction.md).

Run these commands from the model repository in PowerShell. They read existing statistics only; they do not start simulations or recompute state indices.

## Reproduce the frozen data2/data3 figures

This earlier comparison uses only the primary database. For the manuscript heatmaps, use the [three-batch Figure 3 command](#current-figure-3-six-heatmaps).

```powershell
Set-Location D:/Research/extended-hk-model
$FigurePython = 'D:/Research/extended-hk-model/.venv/Scripts/python.exe'
$FigureDatabase = 'E:/ResearchData/ehk/original/20261127/primary/stats-v3.sqlite'
$FigureAnalysis = 'e499b1ab5ff7ddc6480c5578127996e1945eecfd78af2f9a605f0fb7b93a267e'
$FigureOutput = 'E:/ResearchData/ehk/original/20261128/formal-figures'
$env:MPLBACKEND = 'Agg'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$FigureSelection = @('--database', $FigureDatabase, '--analysis-id', $FigureAnalysis,
                     '--origin', 'original-data2', '--origin', 'original-data3')

# Main heatmaps and activity time do not depend on an I_w split.
& $FigurePython -m experiments.paper.main_scan.plot @FigureSelection `
  --history-scope original-design --output "$FigureOutput/main_scan"
if ($LASTEXITCODE -ne 0) { throw 'main_scan plotting failed' }

# Figure 5, algorithm/repost bars with history controls, and cluster/repost plot.
foreach ($FigureCutoff in @('0.6', '0.7')) {
  & $FigurePython -m experiments.paper.mechanisms.network_structure.plot @FigureSelection `
    --history-scope original-design --cutoff $FigureCutoff `
    --output "$FigureOutput/iw-$FigureCutoff/network_structure"
  if ($LASTEXITCODE -ne 0) { throw 'Figure 5 plotting failed' }
  & $FigurePython -m experiments.paper.mechanisms.network_structure.plot_raw @FigureSelection `
    --history-scope original-design --cutoff $FigureCutoff `
    --output "$FigureOutput/iw-$FigureCutoff/network_structure"
  if ($LASTEXITCODE -ne 0) { throw 'history-control plotting failed' }
  & $FigurePython -m experiments.paper.reposting.natural_evolution.plot_cluster_and_repost @FigureSelection `
    --history-scope original-design --cutoff $FigureCutoff `
    --output "$FigureOutput/iw-$FigureCutoff/reposting"
  if ($LASTEXITCODE -ne 0) { throw 'cluster/repost plotting failed' }
}

# This figure already separates St0/Op0/Op2/Op6 and repost probabilities.
& $FigurePython -m experiments.paper.main_scan.plot_trajectories @FigureSelection `
  --output "$FigureOutput/main_scan"
if ($LASTEXITCODE -ne 0) { throw 'trajectory plotting failed' }

# Optional auxiliary subset: separate zero/figures, without overwriting main figures.
& $FigurePython -m experiments.paper.mechanisms.network_structure.plot @FigureSelection `
  --history-scope zero --cutoff 0.6 --output "$FigureOutput/iw-0.6/network_structure"
if ($LASTEXITCODE -ne 0) { throw 'zero-history plotting failed' }
```

Every formal `--output` above is a root directory. Outputs go to `figures/`, or `zero/figures/` for the auxiliary scope. Semantic basenames such as `grad_index_interpret` are used. The raw bar figure's first four panels follow `--history-scope`; its fifth panel always shows Opinion 0/2/6 separately. The main-scan entry writes both heatmaps, activity-time plots and its terminal summary with the same scope. No command copies figures into the paper repository.

The selected revision has 24,566 complete runs: data2 12,279 and data3 12,287; Structure 6,144; Opinion 18,422 (history 0/2/6: 6,141/6,142/6,139). The `zero` subset has 12,285 runs. Figure 5 reads finite I_w and records finite observation counts for each metric. Each run has equal weight; histories and repost levels are pooled by observed counts. Comparisons are descriptive design-set means, not paired intervention effects. Low/high I_w is a working split, not an exact PbS/SbP event-order boundary.

Source selection is explicit: repeat `--origin` or set `EHK_STATS_ORIGINS=original-data2,original-data3`. A single source can still use `EHK_STATS_ORIGIN`. Set only one environment selector; CLI selection takes precedence. Unselected batches are not automatically merged. Missing requested sources, incompatible scientific protocols, obsolete metrics and incomplete or stale records cause an error. Captions retain each source and its count. A default database uses `SIMULATION_STAT_DIR/stats-v3.sqlite`; explicit `--database` is recommended. `--cutoff` takes precedence over `EHK_IW_CUTOFF`.

## Read separate statistics databases

### Pathway-stratified formation features (2026-12-07)

The current Figure 5 uses `mechanisms.network_structure.formation_features` directly from this model checkout and saved statistics; no paper checkout or paper-exported tables are needed. Panels a–c plot rewiring count, saved absolute mean event step and normalized timing, at kh0 for both algorithms. Panel d replaces the old AUC display with raw first-attainment time of `I_s=.8`, among terminal multiple-KDE-peak runs at Structure kh0 and Opinion kh0/2/6. The shared `ehk.analysis.trajectories.first_threshold_attainment` interpolates the first observed crossing on each saved adaptive trajectory; unreached runs remain missing and are counted separately. Means and population SD condition on observed attainment.

Panel e combines PbS/SbP closure (Iw below/at least .6); the last panel slot is the legend. All plotted pathway groups use PbS dashed/open and SbP solid/filled. History 0/2/6 is distinguished by color only. All data panels retain the four repost probabilities. The selected-grid history experiment has its own block estimation and is prepared independently by `reposting.history`.

```sh
python -m experiments.paper.mechanisms.network_structure.formation_features \
  --database /data/data1/stats-v3.sqlite --database /data/primary/stats-v3.sqlite \
  --origin original-data1 --origin original-data2 --origin original-data3 \
  --cutoff .6 --output /external/formation-features
```

This writes five data panels plus the legend, compact feature and first-attainment means/SD/counts, per-run threshold brackets and a source receipt. It reads saved trajectory samples inside the statistics database, opens no raw simulation records and starts no simulations. The older `plot` and `plot_raw` commands above retain their historical pooled-bar layouts.

All original figure entries and `mechanisms.network_structure.grouped_summary` accept repeated `--database` arguments. For the separate data1 and data2/data3 databases, select the physical inputs and the three origins explicitly:

```powershell
$OriginalDatabases = @(
  'E:/ResearchData/ehk/original/20261127/primary/stats-v3.sqlite',
  'E:/ResearchData/ehk/original/20261127/data1/stats-v3.sqlite'
)
$OriginalRevisions = @(
  '--analysis-id', 'e499b1ab5ff7ddc6480c5578127996e1945eecfd78af2f9a605f0fb7b93a267e',
  '--analysis-id', '877fd174178964f17d50daa03bb075e82405ae38ed09496013cab5769abe9edd',
  '--analysis-id', 'e32a24899e6bb8f6c098bb1ad4fca71dcb31fde2af34a78fe0e76f390417094f'
)
$OriginalSelection = @('--origin', 'original-data1', '--origin', 'original-data2',
                       '--origin', 'original-data3') + $OriginalRevisions
foreach ($OriginalDatabase in $OriginalDatabases) {
  $OriginalSelection += @('--database', $OriginalDatabase)
}
& $FigurePython -m experiments.paper.mechanisms.network_structure.grouped_summary @OriginalSelection `
  --cutoff 0.6 --history-scope original-design --output "$FigureOutput/all-original-summary"
if ($LASTEXITCODE -ne 0) { throw 'combined-source summary failed' }
```

The same selection arguments apply to the formal plotting commands above. Each database is opened read-only and closed before rendering. No merged SQLite file is created. The summary receipt lists the resolved input database paths, analysis identities and per-origin counts; per-run CSV rows retain their origin and analysis identity. Duplicate source records are rejected rather than counted twice. Separate analysis identities are permitted when their scientific protocols agree. Multiple revisions of the same origin/run are ambiguous and require an explicit selection rather than an automatic latest-revision choice. Eight old duplicate data2 records were retired from the primary database on 2026-11-29; their formal replacements remain. The explicit three-revision list selects the adopted measurements from both databases. This reads 36,854 selected statistics records: data1 12,288, data2 12,279 and data3 12,287; it does not assert that the simulation design is complete.

For environment configuration, set `EHK_STATS_DATABASES` to a JSON array of paths. This avoids using path separators that also occur in Windows paths:

```powershell
$env:EHK_STATS_DATABASES = ConvertTo-Json -InputObject $OriginalDatabases -Compress
$env:EHK_STATS_ORIGINS = 'original-data1,original-data2,original-data3'
```

An explicit `--database` list takes precedence over `EHK_STATS_DATABASES`. Without either, the existing `SIMULATION_STAT_DIR/stats-v3.sqlite` input is used. The environment setting is only an input list; it does not choose origins or authorize pooling incompatible analyses. Use an explicit `--analysis-id` for each requested revision, as in `$OriginalRevisions` above. All eight entries accept repeated revision arguments. `EHK_ANALYSIS_ID` remains a single revision selector; an explicit CLI revision list takes precedence.

The three-batch selection above applies to Figures 3 and 5, the activity-time heatmap, history bars and trajectory facets. The entries in this guide produce their source receipts and compact summaries in the selected output directory. The revised manuscript Figure 4 belongs to `experiments.paper.reposting.natural_evolution`; the older cluster/repost plotting command above produces a separate diagnostic.

## Computation, display and audit

`grouped_summary.summarize` is the single four-metric Figure 5 calculation. Timing divides stored whole-trajectory event time by positive activity time; AUC uses the existing clipped piecewise-linear integral of saved I_s on normalized time [0,1]. Missing/nonpositive activity time leaves these metrics missing. The formal and audit Figure 5 share `bar_plot.render_figure5`. The formal, history-control and audit bars use the paper's fixed axes from `FIGURE5_AXES`: rewiring events 1e3--1e4 (log), normalized event time 0--0.4, I_s AUC 0.3--0.8, and closed triads 1e3--2e5 (log). Display bounds may truncate bars or mean +/- SD endpoints; numeric exports retain the complete values. SD is not a confidence interval. Main heatmap color scales and trajectory facets retain the paper's existing display conventions, with saturation and out-of-axis values disclosed in their captions.

The cluster/repost moving curve retains its existing adaptive smoother. Its mean and SD band now use the same support and evaluation grid; the former repost band combined arrays evaluated at different x coordinates. This fixes the displayed band without changing saved measurements or Figure 5 summaries.

The dedicated two-cutoff audit additionally exports shared axes across cutoffs, history weights, group migration and direction changes. Its explicit `--output` is an artifact directory, unlike the formal figure roots above:

```powershell
& $FigurePython -m experiments.paper.mechanisms.network_structure.cutoff_audit `
  --database $FigureDatabase --history-scope original-design `
  --output "$FigureOutput/figure5-audit"
if ($LASTEXITCODE -ne 0) { throw 'Figure 5 audit failed' }
```

That audit authenticates the fixed primary cohort itself. Its CSVs are exhibits, not input caches. Keep SQLite, full per-run exports and generated verification figures outside Git (or under ignored `outputs/`). Frozen paper artifacts retain the provenance of the source version that generated them; updating the current renderer does not rewrite earlier receipts.

## Verification on 2026-11-28

The current data2/data3 database was rendered through all five formal entries. Figure 5 original-design .6/.7 and zero .6 matched all 32 summary rows and 32 contrasts in the corresponding frozen paper exhibits (rtol=2e-13, atol=5e-12); source counts matched exactly. The two-cutoff audit was also rerun separately. Main heatmaps, raw/history bars, trajectory facets and both cluster/repost cutoffs rendered successfully. The source database SHA256 stayed `eca4c9a7b82bd6201f70edc17220ba145fa42bba5cd9bb803c9833e11bc95733`.

The following 72 regression tests passed, including source compatibility, history scopes, retained history controls, missing/signed metrics, complete error ranges and the moving-band grid:

```powershell
& $FigurePython -m pytest tests/experiments/test_paper_document_figures.py tests/experiments/test_paper_grouped_summary.py tests/experiments/test_pathway_bar_plots.py tests/experiments/test_main_scan_plot_rendering.py tests/experiments/test_pathway_trajectory_bounds.py tests/experiments/test_iw_endpoint_exports.py tests/experiments/test_mechanism_scope.py tests/experiments/test_pathway_raw_scope.py tests/experiments/pathway_metrics -q
```

## Primary statistics cleanup on 2026-11-29

The verification hash above describes the pre-cleanup input. Eight duplicate early-validation records under analysis `14deaf1d…` were removed; all 24,566 formal documents under `e499b1ab…`, including their keys, bodies and timestamps, were retained exactly. The current database SHA256 is `955d741f19931c4bf6b2fb9447fafb590d2c5f073527f1beb2e29a3be7f08491`. Historical receipts retain their original hashes as dated evidence.

The local [cleanup audit](E:/ResearchData/ehk/original/20261127/primary/retirements/20261129-duplicate-analysis-14deaf1d/cleanup.json) records the old-to-formal key mappings, both body hashes and compact provenance deltas sufficient to reconstruct the retired documents without a database copy. The adjacent [validation receipt](E:/ResearchData/ehk/original/20261127/primary/retirements/20261129-duplicate-analysis-14deaf1d/validation.json) records unchanged bridge references and identical pre/post-cleanup scientific CSV exports. New analysis and figure receipts use the new database hash.
