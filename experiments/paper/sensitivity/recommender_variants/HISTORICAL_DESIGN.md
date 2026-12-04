# Generate the completed-20261120 scientific design from source

The explicit `completed-20261120` design generates new observations for the two older manuscript sensitivity layouts. It requires the model and SMP checkouts, not old bundles, old plotting data or the manuscript checkout. The source configuration is in `historical_design.py`; no Git command or external plan is needed at execution time, including from a source archive without `.git`.

The recovered scientific configuration is authenticated to model commit `d88950fe67d7c971bb10ecea37a20510bfb47ec3`, file `experiments/paper/recommender_variants/design.py`, Git blob `14994941a261a5f6833d500f9c19f0d216f58bd4` (SHA256 `bfd9c1b94c2b412196953e18d576d5bdaec2c90017005b4e0cd033f6902a48a6`). This is the model-owned representation of the completed November design, separate from the later 7,056-path concentration/noise experiment.

## Scientific scope and producer identity

There are **496 groups and nine arms per group: 4,464 trajectories**. The core has nine alpha/q pairs `(.01,.30),(.03,.10),(.05,.05),(.10,.03),(.30,.01), (.01,.10),(.03,.30),(.10,.01),(.30,.03)`, three p values `0,.1,.25` and 16 initial states: 432 groups. At `alpha=q=.05,p=.1`, four additional conditions vary epsilon to `.35,.55` or history to `2,6`: another 64 groups. Core epsilon is `.45` and history is zero. All runs use 500 agents, expected out-degree 15, ten recommendation slots, and a **fixed 2,048-update horizon**. Interval observations occur every 16 updates. The namespace-2 seed formula and original task IDs are retained; sensitivity conditions reuse their matching core seed.

The arms are Opinion, OpinionM9, OpinionRandom, Structure, StructureM9, StructureRandom, OpinionRandomZeta1Noise0, OpinionRandomZeta4Noise0 and OpinionRandomZeta4Noise2. The base OpinionRandom arm is `zeta=1,score_noise=2`; together with the three named additions it supplies the complete 2-by-2 `zeta=1,4` / `score_noise=0,2` factorial. M9 mix rate is `.1`, ranked noise `.1`, weighted random ratio zero, recommendation tolerance `.4` and cache enabled, as recorded in the recovered task parameters.

New plans use **schema 6**, within the `recommender_variants` family profile so that the shared SQLite/bundle services retain one scientific owner. Selection of `--design completed-20261120` is explicit. Default `--design current` remains the schema-5, 7,056-path, 20,000-update/natural-stop protocol. Plans, stopping rules, arm registries and outputs cannot be mixed or resumed across designs.

This restores a scientific design, not the old observations or executable. The completed historical cohort used more than one executable build. New generation binds the selected executable's actual SHA256 and `go version -m` information, plus the recovered design source, in `runtime/historical_design_provenance.json` and `runtime/binding.json`. `historical_runtime_equivalence_claimed` is false. Corrected current dynamics can yield different trajectories and numerical results. No old binary hash, historical outcome or unrecorded ranking-tie rule is assigned to a new run.

## Complete run, analysis and two-figure recipe

Run from the model checkout after installing the normal Python/SMP dependencies. All paths below are caller-selected data/output locations; no saved input is assumed to exist. The `go` command builds the actual selected current producer.

```powershell
$Python = './.venv/Scripts/python.exe'
$MicroSource = '../social-media-models'
$Root = 'E:/ResearchData/ehk/reproduction/new-completed-20261120'
$Binary = "$Root/runtime-build/smp.exe"
$Dataset = "$Root/dataset"
$Analysis = "$Root/analysis"
$Bundle = "$Root/summary-bundle"
$PlotInput = "$Root/plot-input"
$Figures = "$Root/figures"
New-Item -ItemType Directory -Force "$Root/runtime-build" | Out-Null
go -C $MicroSource build -trimpath -o $Binary ./cmd/smp
if ($LASTEXITCODE -ne 0) { throw 'SMP build failed' }

& $Python -m experiments.paper.sensitivity.recommender_variants.study `
  --design completed-20261120 --plan-only
& $Python -m experiments.paper.sensitivity.recommender_variants.study $Dataset `
  --design completed-20261120 --smp-binary $Binary --concurrency 4
if ($LASTEXITCODE -ne 0) { throw 'Generation incomplete; resume with the same command' }
& $Python -m experiments.paper.sensitivity.recommender_variants.plot $Dataset `
  --output $Analysis --tables-only
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
& $Python -m tools.paper_records.bundle export `
  --dataset $Dataset --output $Bundle --require-complete
if ($LASTEXITCODE -ne 0) { throw 'Complete portable export failed' }
& $Python -m experiments.paper.sensitivity.recommender_variants.variants_review prepare `
  --design completed-20261120 --bundle $Bundle --output $PlotInput
if ($LASTEXITCODE -ne 0) { throw 'Historical-design plot preparation failed' }
Copy-Item -LiteralPath experiments/paper/sensitivity/recommender_variants/frozen_20261120/layout.json `
  -Destination "$PlotInput/layout.json"
& $Python -m experiments.paper.sensitivity.recommender_variants.variants_review compose `
  --directory $PlotInput --output $Figures
if ($LASTEXITCODE -ne 0) { throw 'Composition failed' }
```

The two manuscript-layout stems are `figures/core_e45_kh0_summary` and `figures/core_e45_kh0_cells`, with PDF, PNG, SVG and a source manifest. The five factorial contrasts use matched configurations within a task. The separately exported analysis also retains the other family arms and coverage. The copied layout is scientific/publication configuration, not an observed-data cache.

Repeating the generation command authenticates frozen plans, executable bindings, complete arms and raw records, and resumes only pending work. A different executable or configuration requires a new dataset directory. Bundle export authenticates and computes its own portable tables; the prior explicit analysis is useful for inspection but is not a data fallback for export. Composition then reads only the prepared plot input and layout, even when the simulation volume and bundle are disconnected.

For existing historical observations use the separate [frozen input recipe](frozen_20261120/README.md). It preserves their original producer identities and is not required for the source-only generation above.

## Bounded verification

`tests/experiments/test_recommender_variants_historical_design.py` checks the pure source plan, immutable fixed horizon, seed formula, current-design separation, nine-arm runtime dispatch, and actual producer provenance. Four synthetic outcomes (two cells and two seeds; 36 arms) exercise real SQLite analysis, portable export, historical-layout preparation and both figures after disconnecting source directories. These are temporary test fixtures, never scientific evidence or simulated production observations. No full simulation is started by the tests or `--plan-only`.
