# Generate the complete Figure 4 without archived data

This recipe starts with the model and SMP source checkouts and empty data directories. It generates an original-design main scan, computes its primary statistics, measures the fixed six-point bridge sample, and combines the maintained bridge schematic with the three quantitative panels of `cluster_and_retweet_revised`. The former six-panel analysis and policy-separated bridge supplement are retained. No manuscript checkout, old plotting input, native collection or archived statistics database is required.

The main scan has 12 repeats, eight alpha values, eight q values, four p values and St0/Op0/Op2/Op6: **12,288 new trajectories**. Its saved-run IDs also include the six bridge points `(.03,.01),(.03,.03),(.03,.1),(.1,.03),(.1,.1),(.1,.3)`. The bridge sample uses all 12 repeats, both policies at history zero and all four p values: **576 selected source records**. Primary scalar/trajectory statistics and native bridge measurements are different stages; neither replaces the other.

The published historical main scan pooled three original batches and its bridge collection had 575 available records plus one certified exclusion. This source-only recipe creates one complete new batch; it does not pretend to reproduce historical random draws, missingness, counts or producer hashes. The renderer records its actual cohort sizes and scientific identities. All new source records remain in their planned slots; a missing or failed source must be repaired rather than substituted from an archive.

## Full generation, measurement and rendering

Run from the model checkout with its installed Python environment. Select an empty root and the actual SMP source location; the paths below are examples. The generation and collection commands are substantial scientific runs, not read-only plotting actions.

```powershell
$Python = './.venv/Scripts/python.exe'
$MicroSource = '../social-media-models'
$Root = 'E:/ResearchData/ehk/reproduction/new-figure4'
$Raw = "$Root/main-scan"
$Primary = "$Root/primary/stats-v3.sqlite"
$Origin = 'new-figure4-main-scan'
$Bridge = "$Root/bridge-six-point"
$BridgeAnalysis = "$Root/bridge-analysis"
$Figures = "$Root/figures"
$Binary = "$Root/runtime/smp.exe"
$Probe = "$Root/runtime/smp-probe.exe"
New-Item -ItemType Directory -Force "$Root/runtime" | Out-Null
go -C $MicroSource build -trimpath -o $Binary ./cmd/smp
if ($LASTEXITCODE -ne 0) { throw 'SMP build failed' }
go -C $MicroSource build -trimpath -o $Probe ./cmd/smp-probe
if ($LASTEXITCODE -ne 0) { throw 'Probe build failed' }

& $Python -m experiments.paper.run main_scan --run-dir $Raw `
  --smp-binary $Binary --seed-namespace new-figure4-v1 --concurrency 4
if ($LASTEXITCODE -ne 0) { throw 'Main scan incomplete; resume the same command' }
$AnalysisJSON = & $Python -m experiments.paper.analyze gradation `
  --raw-root $Raw --metadata-source record --origin $Origin `
  --database $Primary --concurrency 4 | Out-String
if ($LASTEXITCODE -ne 0) { throw 'Primary analysis failed' }
$PrimaryAnalysisId = ($AnalysisJSON | ConvertFrom-Json).analysis_id
if (-not $PrimaryAnalysisId) { throw 'Primary analysis returned no analysis identity' }

& $Python -m experiments.paper.reposting.natural_evolution prepare `
  --profile six_point --study $Bridge --dataset new-main-scan --run-root $Raw `
  --source-origin $Origin --primary-database $Primary --analysis-id $PrimaryAnalysisId `
  --micro-root $MicroSource --probe $Probe
if ($LASTEXITCODE -ne 0) { throw 'Bridge preparation failed; inspect preparation.json' }
& $Python -m experiments.paper.reposting.natural_evolution collect `
  --study $Bridge --concurrency 4 --resume
if ($LASTEXITCODE -ne 0) { throw 'Bridge acquisition incomplete; resume collect' }
& $Python -m experiments.paper.reposting.natural_evolution analyze `
  --study $Bridge --output $BridgeAnalysis
if ($LASTEXITCODE -ne 0) { throw 'Bridge analysis incomplete' }
$Schematics = (Resolve-Path './experiments/paper/mechanisms/pathway_formation/illustrations').Path
$SchematicOutput = "$Root/schematics"
npm --prefix $Schematics ci
if ($LASTEXITCODE -ne 0) { throw 'Schematic dependency installation failed' }
npm --prefix $Schematics run build
if ($LASTEXITCODE -ne 0) { throw 'Schematic build failed' }
node "$Schematics/scripts/export.cjs" --config "$Schematics/config/paper-202605.json" --output $SchematicOutput
if ($LASTEXITCODE -ne 0) { throw 'Schematic export failed' }
& $Python -m experiments.paper.reposting.natural_evolution.plot_cluster_and_repost_revised `
  --database $Primary --origin $Origin --analysis-id $PrimaryAnalysisId `
  --bridge-analysis $BridgeAnalysis --output $Figures `
  --compact --bridge-schematic "$SchematicOutput/figure4_bridge_mechanism.pdf"
if ($LASTEXITCODE -ne 0) { throw 'Complete Figure 4 rendering failed' }
```

The formal figure, retained full analysis and policy-separated bridge supplement have PDF/PNG/SVG exports. Source counts, support, weights, actual axis limits and output hashes are recorded alongside them. Panel (a) is the schematic; (b,c) read the separately authenticated bridge analysis, and (d) reads the newly generated primary statistics. Rendering does not relaunch either acquisition stage.

For a source-only main scan with several independent batches, choose a different seed namespace, source origin and directory for every batch, analyze each explicitly, then pass repeated database/origin/analysis-ID arguments. Repeating the same seeded scan in different folders does not create independent batches. Bridge preparation selects one explicit batch and matching source root; batch names such as `data2` are not mandatory.

## Recovery and verification

After a stopped main scan, repeat its exact generation command. After a stopped bridge collection, skip `prepare` and use `status`, then the same `collect --resume` command. Frozen plans, source references, executables and measurement protocols are authenticated before reuse. Scientific changes need a new study directory. The fresh complete design needs neither `--skip-unavailable` nor `--allow-unavailable`; those flags acknowledge historical immutable exclusions, not new computation failures.

Once primary statistics and bridge tables have been produced, the rendering command can be tested through `tests/experiments/figure_coverage/run_without_manuscript.py`, which rejects runtime access to the manuscript checkout. The model's existing six-point source tests cover custom batch labels, flat new-run roots and primary origins; they do not infer old `data2` paths. The earlier historical diagnostics under `fixed_subset/` have separate cohort certificates and are not inputs to this new complete Figure 4 workflow.
