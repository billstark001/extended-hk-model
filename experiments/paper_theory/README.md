# Theory manuscript experiments

The design covers matched microscopic and mesoscopic comparisons, relative control, recommendation and collective organization. `src/theory` owns mathematical definitions; the external Go repositories own model stepping. This package selects experiments, freezes plans, executes them, and assembles offline tables and figures.

## Reproduce the historical manuscript from no data

`--profile manuscript_20261012` restores the original 1,884-task scientific design from source (828 measure, 1,056 micro). Its plan fingerprint is exactly `7601b36253f6510e794abd24bfdabee9f19af00b2ae08829f31e30efecaf2cef`. `manuscript_20261012_smoke` restores its bounded 162-task design. Both frozen profiles retain the original fixed opinion-score support radius R=.4, including when epsilon differs; they do not adopt the current R=epsilon rule. Neither reads historical data, Git history or a manuscript checkout at execution. The source blueprint is `evidence/manuscript_design.py`; new execution manifests bind the actual production runtime and identify the restored design separately.

Use the [empty-data reproduction map](../../docs/fresh-reproduction.md) for plan/run/analyze/plot commands, including the separate `network_snapshot` profile and analytical illustrations. This covers the compiled main figures and the three selected supplementary layouts without an old bundle. It is a fresh repetition of the same design, not a claim to reconstruct historical executables or exact observed numbers. Actual near-consensus outcome counts are rendered, including an explicitly empty case panel where appropriate.

The revised `main`/`main_smoke` profiles below split their population designs into independently executable microscopic trajectories and paired mesoscopic predictions. They are not silently substituted for the historical manuscript plan. Generated raw data, SQLite analysis databases, explicit CSV exports and figures all belong outside this source repository; see the [reproduction contract](../../docs/reproduction-contract.md).

## Named tasks

Use `--profile NAME` for `plan` or `run`. Formal and smoke tasks have separate entry modules, `evidence/main_design.py` and `evidence/main_smoke_design.py`. `main` selects all five formal topics; `main_smoke` selects all five short software exercises. The latter never supplies manuscript evidence.

| Research topic | Formal task | Smoke task | Formal trajectories | Manuscript use |
| --- | --- | --- | ---: | --- |
| Recommendation response | `recommendation` | `smoke_recommendation` | 330 measure | RQ2 response; Fig. 3 and supplementary absolute areas across confidence radii |
| Relative control | `scaling` | `smoke_scaling` | 540 measure | RQ1; Fig. 2 and supplementary errors |
| Numerical controls | `numerics` | `smoke_numerics` | 72 measure | Supplementary grid, quadrature and physical-update controls |
| Microscopic / mesoscopic matching | `matched` | `smoke_matched` | 288 micro + 36 pair | Earlier matched layout and supplementary distributions/errors |
| Population structure and variation | `population` | `smoke_population` | 768 micro + 192 pair | Figs. 1/5 and supplementary population comparisons |

Shared trajectories are deduplicated in the aggregate. A fresh `main` plan contains **2124 tasks: 840 measure, 1056 micro and 228 pair**. The `micro` part evolves only microscopic paths; the `pair` part predicts each complete initial opinion/graph state once, independently of its process branches. The frozen historical manuscript blueprint retains its original combined-record schema.

Each scientific topic can be divided into parts, filtered to selected coordinates, and run with different parameters. No dated run cohort has a special planning entry point. See [composable experiments](../../docs/composable-experiments.md) for independently running all mesoscopic tasks and composing analysis from several batches. Source-only finite-account and outcome protocols remain independent research capabilities.

```sh
python -m experiments.paper_theory --help
python -m experiments.paper_theory plan --profile scaling --work-dir /path/to/new-run
python -m experiments.paper_theory run --profile scaling --work-dir /path/to/new-run --publish-dir /path/to/export
python -m experiments.paper_theory resume --run-dir /path/to/new-run --publish-dir /path/to/export
python -m experiments.paper_theory status --run-dir /path/to/new-run
python -m experiments.paper_theory analyze --run-dir /path/to/dataset
python -m experiments.paper_theory plot --run-dir /path/to/dataset --output-dir /path/to/figures
python -m experiments.paper_theory plot --run-dir /path/to/export --tables-only
```

Theme names omit the former `main_` prefix; smoke theme names keep `smoke_`. The aggregate names `main` and `main_smoke` are unchanged. Existing frozen `main_TOPIC` / `main_smoke_TOPIC` datasets remain readable and resumable with their saved names; new CLI selections use the shorter names.

A run directory freezes its selected task name. Resume restores that name from `run_manifest.json`; an explicit different name is rejected. If a bulk root contains several datasets, pass the desired `evidence/NAME` directory to offline commands. Run/resume build or restore verified executables. Plan, status, analyze and plot never launch scientific solvers. Generation accepts `--micro-root`, `--meso-root` and `--backend`.

The common physical parameters are epsilon=.2/.4/.8, alpha=.02, degree=15 and recommendation-list length=10. Current recommendation, scaling and matched topics use B=241 and the default moving representation; scaling tests alpha=.0025/.005/.01/.02/.04/.08. The numerical topic compares B=81/161/241/321 at Q=33 and dt=1, using B241 as its explicit reference; separate B241 quadrature and physical-step controls remain. Figure S3 shows normalized full-energy L1 gaps for all three confidence radii, with Structure4 above Opinion4. Same-peak and different-peak comparisons share each panel; different-peak cells use a fixed purple color rather than the magnitude gradient. Its control rows omit the reference. The population topic retains its B161 fixed-grid scientific design. Matched N=500 ensembles have two initial states and eight conditional processes through tau=480; population comparisons have N=250/500/1000/2000, four initial states and four processes through tau=120. Within this five-topic collection, only analytic measure tasks use joint state/energy stopping. Process replicates remain conditional on their initial state.

The [measure request](../../src/theory/runtime/measure.py) uses `gauss_hermite` with `quadrature=33` except for the Q9 control in Figure S3. The point count Q applies to HK on moving supports and to both rules on the `cell_average` fixed grid.

Current `main`/`main_smoke` profiles and their topic defaults match the Opinion1/Opinion4 support radius to user confidence: R=epsilon (`opinion_tolerance=epsilon`). Their score is `(1-|x-y|/epsilon)_+^zeta`, so its support remains fixed in the normalized opinion gap `(y-x)/epsilon`; the exponents zeta=1 and zeta=4 still distinguish concentration within that support. Confidence comparisons therefore retain the same relative recommendation range while varying user tolerance. An epsilon replacement follows this matching rule unless `--set opinion_tolerance=VALUE` explicitly defines a different platform for a derived experiment. The epsilon=.4 baseline, including `network_snapshot`, keeps R=.4. The epsilon=.2/.8 trajectories have new scientific settings and task identities; use new run directories for them.

The matched renderer retains the manuscript layout: two raw-energy rows with HK/initial0, HK/initial1, Deffuant/initial0 and Deffuant/initial1 columns, followed by node and edge restricted release-area panels. Every conditional microscopic mean includes all recorded processes for that initial state, without terminal-peak selection. The bottom panels compare microscopic areas and bootstrap intervals with the deterministic fixed and moving areas. Both predictions share the same verified microscopic reference and are distinguished in the bottom legend. The single `supplementary/absolute_areas` figure has columns epsilon=.2/.4/.8 and rows HK node, HK edge, Deffuant node, Deffuant edge; these remain release-time diagnostics. Historical tail, initial-state-only, combined-confidence-area, energy-budget and prediction-boundary figure assemblers are absent from this repository; retained analysis and the generic frozen-vector styling utility do not regenerate those figures.

## Matched relaxation and rewiring eligibility

The standalone `matched_relaxation` design supplies microscopic Figure 4, the four-state prediction errors and Figure S5. The lower row of the error supplement uses the independent two-state `matched` study. Earlier layouts remain selectable under `matched`, `matched_relaxation` (six panels with an optional uniform scan) and `response_factors`.

The [design](evidence/relaxation_design.py) crosses HK and Deffuant with Random and Opinion4 at epsilon=R=.4, N=500, degree 15, 10 recommendations, dt=1, alpha=.02, q=.04 and r=2. It reuses the population generator for four opinion/graph starts (17000+i) and eight stochastic continuations per start (24000+100i+j). Each deterministic arm runs once per start, rule and policy. Matching verifies the complete initial hash. Both grids use B=241 and Q=33. Moving runs use two supports per cell and a 1 GiB request working-set allowance.

| Arm | Count | Maximum tau | Stopping |
| --- | ---: | ---: | --- |
| Microscopic, actual lists | 128 | 480 | SMP natural halt after at least 1500 real updates |
| Fixed and moving, finite lists | 16 + 16 | 480 | Joint state and energy checks from tau=120 with patience 40 |
| Moving, edge-stock and receiver caps | 16 + 16 | 10 | All 500 updates, only eligibility changes |

Run from the model checkout with the two sibling solver repositories available. The adapter requires the `kinetic.TraceOptions.RewiringEligibility` API introduced in `social-media-mesoscopic-models` commit `d01b7a1`. The default four workers are independent processes. Use distinct external directories for each batch.

```sh
# Freeze the 192 specifications without starting a solver.
python -m experiments.paper_theory plan --profile matched_relaxation --work-dir /data/ehk/relaxation

# Software check only. Two starts and two processes give 16 micro and 32 pair tasks.
python -m experiments.paper_theory run --profile smoke_matched_relaxation --concurrency 4 --work-dir /data/ehk/smoke-work --publish-dir /data/ehk/smoke-export

# The full experiment and authenticated continuation use the same directories.
python -m experiments.paper_theory run --profile matched_relaxation --concurrency 4 --work-dir /data/ehk/relaxation --publish-dir /data/ehk/relaxation-export
python -m experiments.paper_theory resume --run-dir /data/ehk/relaxation --publish-dir /data/ehk/relaxation-export
python -m experiments.paper_theory plot --run-dir /data/ehk/relaxation-export --figure matched_relaxation --figure rewiring_eligibility
```

Smoke uses N=60, B=21, Q=3, a full window of 4, a split at 2 and a short window of 1. For both profiles, `--part micro` and `--part pair` produce independent batches. Use `--where` to select design coordinates, or `--phase run --task-where 'eligibility="edge_stock"'` to schedule just this arm within the unchanged plan. Other values are `observed`, `finite` and `receiver`. A new radius can be planned with `--set epsilon=0.2`. The tolerance follows epsilon. Solver-only grid and quadrature overrides preserve the microscopic observation grid. The paired horizons, stopping and recording schedule are fixed.

```sh
# Offline composition and rendering. The optional measure source supplies a matching uniform scan.
python -m experiments.paper_theory analyze --source micro=/data/ehk/micro-export --source pair=/data/ehk/pair-export --output-dir /data/ehk/composed
python -m experiments.paper_theory plot --run-dir /data/ehk/composed --figure matched_relaxation --figure rewiring_eligibility
```

Add `--source measure=/data/ehk/recommendation-export` to the analysis command for the independent uniform reference in `matched_relaxation`. Without a compatible scan, panel (a) shows the empirical microscopic, fixed and moving log factors. This adds no scan tasks to the 192. Use `--plot-set epsilon=0.2` to select a radius explicitly. Otherwise the renderer prefers .4 among the selected observations and falls back to the smallest available radius. Both policies must be complete on every selected initial state. Each method must use a consistent discretization across policies, dynamics and initial states within a comparison.

### Full-window Figure 4 and prediction errors

Request these layouts explicitly on the four-state design. Regenerate the analysis once from recorded observations to produce the full-window tables. The microscopic figure can also use a complete micro-only export.

```sh
python -m experiments.paper_theory analyze --run-dir /data/ehk/relaxation-export --output-dir /data/ehk/full-window
python -m experiments.paper_theory plot --run-dir /data/ehk/full-window --figure microscopic_relaxation
python -m experiments.paper_theory plot --run-dir /data/ehk/full-window --figure prediction_errors --benchmark-dir /data/ehk/matched-analysis
```

The two figures may share one invocation with repeated `--figure` options. Use `--benchmark-dir` only with `prediction_errors`. Its lower row reads the same moving-support observations as `response_factors`, with two starts at epsilon=.2, .4 and .8. The upper row compares the four matched starts at .4 against fixed and moving predictions. The two studies retain separate plan, manifest and input hashes in the figure manifest. The display of cumulative node errors stops at 100. All four-state estimates use the complete horizon.

The tables `relaxation_full_clocks`, `relaxation_full_contrasts` and `relaxation_full_means` set K=H=480. Both loss channels extend to the end, so the tail is zero. The signed edge-time change equals the share term plus the two timing terms and the terminal-reference correction. For the log step, divide the Opinion4 minus Random difference in the amplitude-normalized replacement moment by the logarithmic mean of the two edge times. The balance of the log edge factor goes to the post-replacement step, including the reference correction. Subtract the log node factor to obtain the change in Delta (negative of `drop`). Compute these quantities separately within each state and give each state equal weight in each paired bootstrap draw. The four-state means and intervals in Figure 4 use microscopic processes only.

For another analysis of the same bundle, use `analyze --run-dir /data/ehk/composed`. If a previous reader left SQLite sidecars and a new composition is needed, close readers and run that in-place analysis once to seal the database before reusing the output directory. Keep the database and its sidecars together as described in the [SQLite storage guide](../../docs/sqlite-storage.md).

### Native observations and analysis

* `experiment.sqlite` preserves actual steps only. Step k records the energies after update k and cumulative signed edge changes at frozen opinions and after opinion motion, including moving compression. Their sum equals the change from the initial edge energy. Moving snapshots include native positions, masses, joint edges, display projections and a single-update ledger. Microscopic snapshots include continuous opinions and sorted directed targets. Every arm keeps its actual terminal frame. Full SMP checkpoints remain in the source dataset under `micro/checkpoints/`, with dataset-relative references and hashes.
* In the microscopic `relaxation` document, row i describes the pre-acceptance lists for update i to i+1. Full histories include nonempty discordant and compatible counts, their intersection, the discordant-count histogram, expected replacement loss, stability and displacement. Through tau=30 the flattened cell arrays retain counts, first and second sums of discordant counts, nonempty and eligible counts and expected losses. Reconstruct the same-state recommendation law from empirical masses. Forward eligibility at frame k>0 belongs to update k, and frame zero is a sentinel.
* `relaxation_runs`, `relaxation_coverage` and `relaxation_comparisons` record actual and held times, diagnostics and source IDs. The analysis grid contains 0, the first update, then multiples of .1 through H=480. Only a verified natural or joint stop permits holding energies and cumulative budgets. Snapshots, lists, plateau checks and terminal peaks use real observations. Short arms end at 10. Incomplete process groups supply no conditional estimate.
* `relaxation_clocks`, `relaxation_contrasts`, `relaxation_factors` and `relaxation_errors` use the conditional mean of raw paths before normalization. Signed loss moments use interval midpoints through K=30. Later net change and the terminal-reference correction remain separate. Each initial state has 1000 paired whole-process draws across policies, seeded with 87231+i. The log-factor average weights initial states equally within each draw. Intervals are conditional 95% percentiles. Undefined statistics retain their valid-draw counts. `relaxation_area_errors` and `relaxation_discrepancies` distinguish signed residual areas after tau=20 from raw-energy absolute discrepancies.
* `eligibility_curves` and `eligibility_windows` compare the observed lists, finite-list factors and the two caps on the same microscopic states. Figure S5 shades the infeasible region above `conservative_bound`, the mean neighbor exposure divided by its value at discordance 1/k. Only the display clips this bound to one. The tighter receiver cap remains available as `receiver`. The `eligibility_path_windows` table retains each process for checks of both bounds. `forward_curves` and `forward_errors` compare the three independent moving predictions against the same microscopic mean through tau=10. Loss is minus the cumulative replacement budget. Both loss and residual edge errors use initial microscopic edge energy as denominator. Signed curves and integrated absolute errors are percentages. Changes in the latter use paired draws of the cap minus finite prediction error. `eligibility_means` and `forward_means` average over conditions after normalization. The `forward_error_means` table averages absolute discrepancies after integration within each condition. The `edge_D_lower_bound` column of `forward_errors` reports the short-window discrepancy times 10/480 for the formal design. Compare it with `moving_edge_D_full` without extending the controls.

## Pure microscopic population experiment

The [microscopic runtime architecture](../../docs/theory-micro-runtime.md) describes how this adapter reuses SMP stepping, why the native batch command needs API adaptation for this design, and which build work can be removed.

`population_micro` is an independent experiment, separate from the original `population` and immutable manuscript profiles. Its complete grid contains Random, Opinion4 and Structure4 at N=250/500/1000/2000/4000, both HK and Deffuant, epsilon=.2/.4/.8, and four initial states with four conditional processes each: **1,440 microscopic trajectories and no measure/pair tasks**. Selecting epsilon=.4 retains all three laws and all five sizes, giving **480 trajectories**.

The default physical cap is **20,000 completed synchronous rounds**. With alpha=.02 this is tau=400. Unless a shorter horizon is explicitly requested, an alpha replacement adjusts the tau horizon to preserve the same physical cap. Early stopping follows the EHK implementation: 61 consecutive rounds with no successful rewiring and maximum opinion displacement below 1e-7. Each record retains its actual terminal time and stop reason. This is distinct from the mesoscopic state/energy stopping rule. B161 remains the microscopic observation histogram grid; it does not schedule a mesoscopic prediction.

Each recorded time retains continuous opinion variance (`exact_variance`) and continuous-opinion node/edge energies (`exact_node_energy`, `exact_edge_energy`). The default record_tau=.1 at alpha=.02 records every five physical rounds, additionally retaining t=0, t=1 and the actual terminal round. Energy histories are exported in `micro_energy`; complete variance histories remain in the portable frame columns. Excess concordance uses the saved joint-edge distribution and its actual source/target marginals at t=0,1,200,1200,1500,6000,12000,20000 and the actual terminal round, whenever reached. No later observations are fabricated after early stopping. `evidence.exploration.plot` can render the node/edge energy histories without imposing monotonicity or requiring a prediction.

```powershell
# Full grid, including all three confidence radii. Planning starts no solver.
python -m experiments.paper_theory plan --profile population_micro --work-dir MICRO_WORK
python -m experiments.paper_theory run --profile population_micro --work-dir MICRO_WORK --publish-dir MICRO_EXPORT --concurrency 2
python -m experiments.paper_theory resume --run-dir MICRO_WORK --publish-dir MICRO_EXPORT --concurrency 2

# Figure-5 confidence radius only; use separate work/export directories.
python -m experiments.paper_theory plan --profile population_micro --where epsilon=0.4 --work-dir FIG5_WORK
python -m experiments.paper_theory run --profile population_micro --where epsilon=0.4 --work-dir FIG5_WORK --publish-dir FIG5_EXPORT --concurrency 2

# Offline tables and the pure-micro population layout from the exported data.
python -m experiments.paper_theory analyze --run-dir FIG5_EXPORT
python -m experiments.paper_theory plot --run-dir FIG5_EXPORT --figure population_micro --plot-set epsilon=0.4 --output-dir FIG5_FIGURES
```

The profile supports `--where` coordinate selection and `--task-where` operational subsets just like the other profiles; it does not require existing data. Specify `--phase run` when executing only an operational task subset. A shorter `--horizon` is in tau units and is intended for explicitly identified short experiments or validation; a requested horizon beyond 20,000 physical rounds is rejected. `--part pair` and `--part measure` select no available tasks. Numerical replacements (`bins`, `quadrature`, `opinion_method` and `moving_*`) are rejected for this profile instead of changing metadata for an unchanged microscopic observation grid.

Original population records ending at t=6000 remain valid observations through that time. Their binned distributions and scalar histories are not a recoverable network/RNG checkpoint, and do not count as completed 20,000-step/naturally stopped experiments. Ordinary `resume` only resumes the owning frozen plan; it cannot extend a historical plan by changing its horizon. Preserve original task and producer identities when using old data in explicit offline composition.

Inspect old observations against the new frozen plan without launching a solver:

```powershell
python -m experiments.paper_theory.evidence.micro_reuse --source G:/theory-main-figures/20261012_040418_paper_8arWRU --target-plan FIG5_WORK/evidence/population_micro/plan.json --output-dir MICRO_REUSE_AUDIT
```

The audit distinguishes compatible observed prefixes, authenticated checkpoints and missing coordinates. A compatible 6,000-step prefix without a full checkpoint requires replay from the initial state under the new stopping contract. It does not reduce the number of microscopic executions needed for the new long-run design. In particular, 272 matching epsilon=.4 prefixes plus 208 new coordinates still require the complete 480-task execution when none has a recoverable state.

The pure-micro layout uses each process's actual terminal observation by default; early stops and horizon endpoints remain distinguished in the tables. An explicit `--plot-set 'observation="snapshot"' --plot-set tau=120` instead selects a common observed snapshot. It requires actual coverage by every process, and does not fill later observations with an early terminal state.

### Formal microscopic structure and release figure

The registered publication layout `population_release` produces the formal 2-by-4 Figure 5. Its source-defined experiment is the complete `population_micro` design above at epsilon=.4: three recommendation laws, five populations, both update rules and four initial states with four conditional processes each. Standard analysis computes each process's actual terminal opinion variance and excess concordance, and its node/edge release areas over its own complete observed window using the public guarded-tail `release_clock`. A process's log area ratio is calculated before averaging four processes within each initial state, then averaging the four initial-state means equally; errors are one SEM across those four means. Analysis persists authenticated `population_release_processes`, `population_release_groups` and `population_release_summary` tables, with 480 process identities, 600 metric-specific initial-state means and 150 configuration means/SEM at each selected epsilon.

```powershell
python -m experiments.paper_theory analyze --run-dir MICRO_EXPORT --output-dir MICRO_ANALYSIS
python -m experiments.paper_theory plot --run-dir MICRO_ANALYSIS --figure population_release --plot-set epsilon=0.4 --output-dir NEW_RELEASE_FIGURES
```

Plotting reads the authenticated analysis tables and validates the 20 physical initial states shared across algorithms and rules. It neither opens original raw trajectories nor recomputes release clocks or uncertainty. A copied portable analysis directory works independently of the original run and manuscript checkout. An explicit `--plot-set producer_cohort=JSON_STRING` selects a cohort if several producers coexist; incompatible scientific settings are rejected rather than pooled. The formal layout requires the complete three-law/five-N matrix; the separate `population_micro` layout remains the general 2-by-3 structure/W/I diagnostic for partial selections.

Every point is filled and has a 1.55-point marker, half the earlier central-marker diameter. Fixed small offsets in log2(N) separate the six series in the left panels and three recommendation series in each right panel; nominal N ticks, means and SEM remain unchanged. `plot_manifest.json` records the true N, displayed N, offset and checked mean/SEM for all 150 points. Right-side scales are shared across the two update rules. Plateau-check diagnostics remain in the numerical analysis for provenance and do not control the display.

The maintained standalone capture is an optional reuse/export route for an existing complete pure-micro bundle. It writes compact process/group/summary CSVs, a protocol and source hashes; the same renderer accepts these explicitly supplied files:

```powershell
python -m experiments.paper_theory.evidence.population_release --source MICRO_ANALYSIS --output-dir NEW_RELEASE_CAPTURE --verify-raw
python -m experiments.paper_theory.evidence.population_release_figures --summary NEW_RELEASE_CAPTURE/figure5_summary.csv --groups NEW_RELEASE_CAPTURE/groups.csv --protocol NEW_RELEASE_CAPTURE/protocol.json --output-dir NEW_RELEASE_FIGURES
```

Short naturally stopped processes do not provide unobserved fields at tau=120: the formal layout retains each process's own terminal structure and complete observed energy window, without held or extrapolated tails. This policy is recorded in both routes' protocols and captions. The capture's optional `--verify-raw` check verifies original raw SHA256 against the sealed export; omit it when reproducing solely from a portable authenticated bundle.

## Energy discrepancy and release clocks

The formal energy discrepancy is the normalized L1 gap `D = integral_0^T |U(tau)-U_ref(tau)| d(tau) / (T U_ref(0))`, separately for node and edge energy. It compares full energy curves without subtracting an independently estimated plateau. Analysis stores D and its interval bounds as fractions; only percentage displays multiply by 100. A nonpositive initial reference energy makes the normalized value undefined, while the unnormalized integral and its status remain available. This replaces residual-release-area differences in Figure 2, Figure S3 and the error panels of `response_factors`. The earlier `matched` layout retains the release-area observable itself.

The formal window policy is `pair_max_last_value`: T is the larger of the two actual recorded endpoints, and the shorter curve is held at its final recorded value. This extension is an explicit approximation, not an observation. Tables and plot metadata retain T, both observed endpoints, both held durations, normalization status and observed-coverage status. Piecewise-linear integration includes zero crossings of the energy difference. `--comparison-metric integrated_absolute_gap` selects the unnormalized diagnostic for scaling and numerical-control plots; `--comparison-window-policy common_observed --comparison-horizon T` instead requests a fixed window that both records must cover, without extension. Missing coverage is reported rather than treated as zero discrepancy.

The earlier `matched` Figure 4 uses all-process raw curves from `matched_curves` and own-endpoint release areas from `conditional_means`. The two energy rows retain microscopic means and pointwise bootstrap bands, with both deterministic predictions. The bottom two panels show microscopic node and edge areas with conditional bootstrap intervals and the fixed/moving deterministic areas, in scaled-time units without percentage conversion. Complete initial/producer/process identities and the shared microscopic reference are checked before drawing the microscopic mean and interval once. Terminal-peak comparison tables remain separate scientific diagnostics and do not split the figure's ensemble. The `response_factors` error panels independently use normalized L1 of the all-process mean from `conditional_energy_gaps`.

Figure 1(d), Figures 3 and 4, and their release-time supplementary figures retain their release-clock definitions because release time is their scientific target. The first two `response_factors` panels likewise retain the Opinion4/Random release-area ratios; only its last two panels use normalized L1 energy gaps. Release-clock tables and formal energy-discrepancy tables describe distinct quantities. Refresh older analysis bundles with `analyze` before drawing new gap panels; plotting does not infer that statistic from old area summaries.

## Retained and removed designs

The manuscript's source-replay energy-accounting audit and independent fixed-ensemble grid audit use epsilon=.2/.4/.8 through `evidence/energy_audit.py` and `evidence/grid_audit.py`. The energy replay retains its source parameters, including the historical fixed R=.4; the standalone grid design follows the current R=epsilon rule. Their plans and raw records are separate from the original main batch. Historical 762-job validation and 346-job follow-up batches remain defined by their own authenticated frozen plans. Historical generation modules and their separate executor have been removed. `theory.runtime.historical` validates their saved job/build identities and reads gzip records without rewriting them; `paper_theory.historical` and the manuscript report modules assemble the retained supplementary tables. Their saved analysis protocols remain distinct from `evidence/protocol.py`, which defines the current manuscript study.

Removed code includes `energy_scan` baseline/expanded/channel-scaling generation and whole-grid plot menus, the old alternative scaling/release/ nominal-population sweeps, the duplicate microscopic population design, old parameter-clock fitting and plotting, historical smoke/minimum/extended variants, unrun robustness/alpha/confidence extensions, and superseded historical figure assemblers. The old analysis libraries retain the tables used by the supplement; they no longer emit those obsolete plot menus.

The nominal-N analytic closure scan had no retained figure or supplementary evidence role. Its 90 exclusive formal tasks (20 smoke) are removed. Overlapping recommendation/scaling/numerical tasks remain. Original scientific settings remain available; fresh split population task identities explicitly declare their execution part; the selected roles and aggregate plan fingerprints change. **Use a new run directory for the revised design.** Offline analysis and plotting still read the original frozen 1884-task dataset and its saved protocol, without regenerating a plan or rewriting raw records.

## Energy accounting and fixed-ensemble grid audits

The public module commands below are sufficient for reproduction; a local batch launcher is optional. The historical B161 audit retains its original source parameters. Current moving B241 sources can be selected explicitly without changing their recommendation radius or moving representation.

The two audit modules have independent resumable run directories. The energy audit replays 90 source-identified uniform/random-mixing measure trajectories: three confidence radii, both update rules, five recommendation laws and r=.25/2/10. It records every physical opportunity through tau=30, including the pre-transport replacement and endpoint-motion energy budgets. It also reads the original long-window conservation diagnostics as a separate cohort.

The grid audit asks how well a moving-support prediction matches the same microscopic ensemble as spatial resolution changes. The main numerical controls in Figure S3 instead compare measure-map predictions with a reference map. The grid audit takes the moving representation, matched population, quadrature and spatial controls from `main_design.formal_settings`. It retains HK Random at r=10 and N=500 through tau=30. Each radius has four physical starts (seeds 17000 through 17003). Each start has 16 stochastic branches (seed 24000 + 100 times the start index + branch index) and four deterministic predictions at B=81/161/241/321, Q=33. All 192 microscopic and 48 prediction tasks must pass identity and coverage checks.

Each branch is observed at B=241. At the endpoint both the microscopic histograms and the moving predictions' `projected_rho` are conservatively projected to 81 bins. W1 compares the conditional mean histogram against the prediction. Native moving weights belong to individual atoms. They cannot be read as cell masses. The node and edge discrepancies use the shared full-energy D estimator on the common observed window [0, 30] with no tail extension. Output fractions become 100D in plots and tables. Each release area uses its own finite-window tail estimate in scaled time. It does not establish a long-time plateau. All four predictions use the same resampled processes within a start (1,000 whole-process resamples, 95% intervals). B241 marks the standard prediction grid. The reference for each error is always microscopic.

Both defaults use epsilon=.2/.4/.8, alpha=.02, dt=1, degree=15, recommendations=10 and no background diffusion. The grid audit records `opinion_tolerance=epsilon`, consistent with the current main design; its Random recommendation law does not use this radius. The energy audit faithfully replays each source trajectory's recommendation radius, so a frozen manuscript source keeps R=.4 at every epsilon rather than being recalibrated. New audit records do not extend or change the frozen 1884-task batch.

```sh
python -m experiments.paper_theory.evidence.energy_audit --source-bundle "$ANALYSIS_BUNDLE" --run-dir "$ENERGY_AUDIT_RUN" --meso-root "$MESO_ROOT" --micro-root "$MICRO_ROOT" --concurrency 2
python -m experiments.paper_theory.evidence.energy_audit --source-bundle "$ANALYSIS_BUNDLE" --run-dir "$ENERGY_AUDIT_RUN" --meso-root "$MESO_ROOT" --micro-root "$MICRO_ROOT" --report-only
python -m experiments.paper_theory.evidence.grid_audit plan --directory "$GRID_AUDIT_RUN"
python -m experiments.paper_theory.evidence.grid_audit run --directory "$GRID_AUDIT_RUN" --meso-root "$MESO_ROOT" --micro-root "$MICRO_ROOT" --concurrency 2
python -m experiments.paper_theory.evidence.grid_audit analyze --directory "$GRID_AUDIT_RUN"
python -m experiments.paper_theory.evidence.grid_audit plot --directory "$GRID_AUDIT_RUN"
python -m experiments.paper_theory.evidence.grid_audit plot --tables-only --directory "$GRID_AUDIT_RUN/analysis" --output-dir "$FIGURE_DIR"
```

For the grid audit, choose a new external directory. `run` freezes the plan, builds the solver, resumes compatible records, analyzes all trajectories and exports both plots and tables. The optional `plan` step never launches the solver. For a six-task software check add `--smoke` to plan/run in a separate directory. The default backend is Accelerate on macOS and pure Go elsewhere. The B321 requests allow a 1 GiB working set per worker. The driver records the affected IDs and effective request fingerprint in `request_limits.json`. Never mix this design with fixed-cell records or use these results as the source of the earlier three-grid table.

Raw records and per-task receipts are committed together in `experiment.sqlite` through the shared document writer. After it closes, the runner checks all records from the main database and publishes `execution.json` with its SHA-256. Copy a run only after completion. Keep the plan, binding, request limits, completion receipt and sealed database together for offline analysis. `analyze` rebuilds `analysis/analysis.sqlite`, a manifest and CSV exports (`conditional_ensemble_grid`, `comparison_fields`, `grid_summary`). `plot` checks the run and reads the analysis database. For portable rendering copy only `analysis.sqlite` and its adjacent `manifest.json` to a new folder and use that folder with `--tables-only`. The plot manifest records whether the raw database was checked.

The default `figures/` contains `grid_audit.pdf`, its PNG and caption, a rendering manifest, and three booktabs fragments. `grid_audit.tex` reports endpoint W1, `grid_energy.tex` reports both 100D channels and `grid_relaxation.tex` reports finite-window release areas for the conditional microscopic mean and the four predictions.

For a current moving B241 source bundle, plan the 90 short-window traces and export existing long-window conservation diagnostics without running a solver, then run the budget audit with automatic analysis, TeX tables and PDF/PNG diagnostic plots:

```sh
python -m experiments.paper_theory.evidence.energy_audit --source-bundle "$ANALYSIS_BUNDLE" --run-dir "$ENERGY_AUDIT_RUN" --bins 241 --opinion-method measure_moving --plan-only
python -m experiments.paper_theory.evidence.energy_audit --source-bundle "$ANALYSIS_BUNDLE" --run-dir "$ENERGY_AUDIT_RUN" --bins 241 --opinion-method measure_moving --meso-root "$MESO_ROOT" --micro-root "$MICRO_ROOT" --concurrency 2
```

The moving post-replacement budget includes endpoint transport and common-support compression; it does not isolate pure endpoint motion. Existing conservation maxima do not supply the unsaved replacement/transport budget decomposition.

Keep bulk records under model `outputs/`. The manuscript publishes the compact audit summaries and provenance in `artifacts/theory_audits_20261119/`.

## Fixed and moving channel comparison

`evidence/channel_diagnostics.py` owns the current B241 finite-step comparison: two representations of 90 physical configurations, using epsilon=.2/.4/.8, HK/Deffuant, five recommendation laws, r=.25/2/10, alpha=.02, dt=1, Q33 and opinion-score support radius R=epsilon. Both start from the uniform/random-mixing design and record all 1500 opportunities through tau=30 without early stopping. The fixed-cell and moving-support initial representations remain explicit.

```sh
# Independent source-only generation; no old data or manuscript checkout needed.
python -m experiments.paper_theory.evidence.channel_diagnostics plan --run-dir NEW_CHANNEL_RUN
python -m experiments.paper_theory.evidence.channel_diagnostics run --run-dir NEW_CHANNEL_RUN --meso-root MESO_ROOT --micro-root MICRO_ROOT --concurrency 2
# Or authenticate the two already completed source-replay audits, without rerunning them.
python -m experiments.paper_theory.evidence.channel_diagnostics analyze --fixed-run FIXED_AUDIT --moving-run MOVING_AUDIT --output-dir CHANNEL_ANALYSIS
python -m experiments.paper_theory.evidence.channel_diagnostics plot --run-dir CHANNEL_ANALYSIS
```

The fresh run executes 180 budget traces once, then analyzes and plots them; it does not require preliminary scalar scans. Repeating the same run resumes verified records. Existing-run analysis retains each original task, plan, producer binding and raw hash instead of adopting those records into the new execution cache.

Analysis reports local and cumulative R/M signs, budget and conservation residuals, every above-threshold energy increment, maximum recovery relative to initial energy, positive variation, and consecutive rising intervals. The sign threshold is 1e-12 E_star. Moving M includes endpoint transport and support compression. The compact analysis consists of authenticated CSV/JSON and representative NPZ curves; plotting uses only these local products and launches no solver. `channel_diagnostics.pdf/png/txt` compares recovery amplitude and persistence, the declared Deffuant Opinion4 example, and its fixed-grid interval budgets. The interval is selected from the observed maximum recovery; an empty recovery case is rendered explicitly. This comparison uses its own tau<=30 conservation diagnostics rather than a longer, separate source cohort.

## Retained energy-curve fitting and single-slot plots

Energy-scan fitting remains available as an offline capability. A slot is one `(dynamics, epsilon, alpha, q/alpha)` combination. `fit-slot` exports descriptors, node/edge low-parameter fits and the edge mixture fit; `plot-slot` additionally renders one PDF/PNG showing raw energies, fitted curves and release quantiles. Neither command needs a full grid, current solver, build or simulation.

```sh
python -m experiments.paper_theory fit-slot --run-dir /path/to/raw_shards/hk_alpha_0.01.npz --dynamics hk --epsilon 0.4 --alpha 0.01 --ratio 3.125 --output-dir /path/to/slot-output
python -m experiments.paper_theory plot-slot --run-dir /path/to/raw_shards/hk_alpha_0.01.npz --dynamics hk --epsilon 0.4 --alpha 0.01 --ratio 3.125 --output-dir /path/to/slot-output
```

`--run-dir` accepts an expanded shard, its `raw_shards` directory or parent, or a baseline `energy_curve_parameterization.npz`. Coordinates must match the saved archive and protocol. Baseline physical time is converted to tau; coarse recording restores the saved first-step energies using the saved physical dt. The output contains `descriptors.csv`, `low_parameter_fits.csv`, `edge_timescale_fits.csv` (when identifiable), and `slot_manifest.json` with the source hash and selected coordinates. Use a separate output directory per slot.

The retained `expanded/fit/node.py` supports Gompertz, exponentiated Weibull and rational quadratic Bezier quantile fits for both channels. `expanded/fit/edge.py` supports the fast KWW component plus observed node survival, including the unidentifiable fast shape at q=0. Their public `low_parameter_fits` and `fit_edge_timescales` functions remain importable; `parameterize` accepts the supplied saved slots rather than requiring the old complete scan. Empirical fits retain the historical finite-window tail normalization and do not supply new manuscript evidence by themselves. `expanded/config.py` now contains fit conventions only; scan designs, generation, full-grid summaries and parameter-clock workflows remain retired.

## Storage and recovery

Keep Python, control logs, dependency caches and executable mappings on local storage. `--control-dir` chooses a persistent directory outside the bulk run; the default control directory is under the system temporary directory. Never delete it while pending commits remain. `--spool-mib` defaults to 4096 and limits aggregate staging. Committed results are removed from the local spool.

Plan/binding/status metadata use small JSON; measure arrays use NPZ. Micro records use frame-streamed `.msgpack.lz4` with float64 arrays, shape/dtype, content hashes and LZ4 checksums. Legacy JSON/gzip readers remain. Shared predictions live in `micro/pairs/` and must accompany `micro/raw/`; the formal microscopic design still has 228 pair dependencies, outside the 1056 process IDs. Scientific source/backend/request changes require a separate run.

External I/O errors wait with cancellable backoff. Completed results are staged locally, copied to a same-volume temporary file, flushed, verified and renamed. Resume recovers pending commits before scheduling. Independent scientific failures are recorded while other tasks continue; subprocess transport/timeouts retry with the same IDs and seeds. Protocol/source failures and interruption cancel active children. Partial analysis is diagnostic; publication plots and final export require every task in the selected profile.

## Historical data and portable figures

Historical 1884-task datasets retain their original frozen plan, metadata and scientific protocol. Binary micro records and shared predictions must remain together; legacy JSON/gzip readers are also supported. Migration receipts belong with the dataset. The one-time converter and its CLI are retired; see [historical data compatibility](MIGRATION.md).

Current publication layouts read the portable SQLite experiment bundle through `evidence/figures.py` and `evidence/publication.py`. Authenticated historical CSV bundles remain readable through the same analysis interface. The old `main_figures.py` / `table_figures.py` split is removed. `--tables-only` remains accepted and selects this same complete implementation. Areas retain rebounds/negative excursions, own endpoint references and observed horizons. Terminal stability alone does not establish an infinite mean.

See [installation](../../docs/runtime-dependencies.md) and [architecture](../../docs/architecture.md). The CAS study is literature motivation, not a required raw dataset for the theory workflow.

## Shared experiment lifecycle

Both `paper_theory` and `paper` now use `src/common/experiments` for named-task selection, immutable plans/manifests, coverage, exclusive sessions, recovery locks, stage dispatch and task completion journals. Execution reuses `common.runtime` for bounded threads/processes, cancellation, transport retries and storage staging. `common.pipeline.Context` continues to cache observable computations inside a process; it does not schedule durable experiment tasks.

The study modules register parameter designs and scientific analysis/figure stages. Model adapters own the request/result contracts and persistence: mesoscopic NPZ, microscopic binary/shared-pair records, original-paper SMP simulation directories and SQLite statistics. Historical audit data uses a read-only adapter. The old executors, workflow dispatchers, historical design generators and forwarding modules have been removed; there are no code aliases for those modules.

Existing CLI arguments, binary wire protocols, raw record layouts, SQLite columns, NumPy blob encodings, seeds and frozen task identities remain unchanged. Existing frozen plans are authenticated and read on resume rather than regenerated from current designs. Previously saved long topic names are interpreted only at this metadata boundary; new CLI task selections use the shorter names.

Task completion displays the count, per-task elapsed time, total elapsed time and a throughput-based ETA. Cache hits are identified separately and do not provide computational timing samples. Failed/deferred tasks remain missing from coverage; partial statistics or simulation batches do not become complete status reports.

The fresh-read audit remains active through scientific stages and their final reports, then ends before cleanup of the verified generated temporary directory. Each attempt, its local control directory and its publication directory receive a separate `cleanup.json`. A cleanup failure is reported there and on stderr; it preserves the scientific outcome and any original exception, so already saved results do not require recomputation merely because local housekeeping failed.

`--binding-batch` lets the owning task adapter opt into its public runtime's native batch launcher: mesoscopic measure tasks in `paper_theory`, and SMP scenarios in `paper.run`. The default uses the common task scheduler. The shared experiments package knows only a generic batch callback, never either runtime API. Adapters validate the returned identities and completion markers, persist the same record formats, and isolate native launchers in cancellable process groups. Native batch completion timing includes the enclosing batch latency; it is not solver-only per-request CPU time. Micro/shared-pair theory tasks retain their binary adapter.

No scientific protocol is merged merely because it has similar settings. Current bootstrap intervals, historical resampling protocols, original-paper observable selection and SQLite estimators stay with their studies.


## Run, analyze, plot

There are three computational stages. `run` owns simulation/binary execution; `analyze` owns extraction, comparisons, bootstrap, fitting and variance components; `plot` only renders local observations and statistics from `experiment.sqlite` or an authenticated historical CSV bundle. Plan/build/resume remain run lifecycle operations. Binary requests, source manifests and raw codecs are unchanged. Original run/resume CLI invocations still perform all three stages. Use repeated `--phase run|analyze|plot` options to select stages explicitly.

```sh
# Same full workflow as before; derived data and figures are placed locally.
python -m experiments.paper_theory run --work-dir /path/to/new-run --publish-dir /local/results
# Run simulations only.
python -m experiments.paper_theory run --work-dir /path/to/new-run --publish-dir /local/results --phase run
# Export existing frozen data while its disk is connected.
python -m experiments.paper_theory analyze --run-dir /path/to/dataset --output-dir /local/results
# Recompute statistics from the local experiment database with the raw volume disconnected.
python -m experiments.paper_theory analyze --run-dir /local/results
python -m experiments.paper_theory analyze --run-dir /local/results --force
# Full figures, including curves/bands and field snapshots, from the local analysis bundle.
python -m experiments.paper_theory plot --run-dir /local/results --output-dir /local/figures
```

Each exported experiment directory owns one `experiment.sqlite`, alongside its small `plan.json`, `data_manifest.json`, `report.json` and `analysis_manifest.json` metadata files when analysis is present. A composed analysis also retains `composition.json`. The database contains authenticated observation documents, losslessly compressed NumPy arrays, derived tables and incremental analysis artifacts. Parameters, initial/branch identities, exact seeds, separate recording clocks, native field shapes and dtypes, shared-pair relationships and original producer/raw hashes remain explicit. The main export/analyze path creates no per-record `data/` CSV files, per-table `tables/` files or per-configuration `analysis_cache/` directories. SQLite writes may temporarily create WAL sidecars; close/checkpoint the writer before copying the finished experiment directory. Extraction adds no thresholding, interpolation or tail extension.

Incremental extraction reuses unchanged observation documents after authenticating their raw identities and stored content hashes. Derived blocks are cached inside the same database by physical comparison group and artifact kind (measure summaries, micro summaries, conditional curves, representative fields, population variation). Keys include selected task identities, relevant document hashes, analysis settings, record metadata and estimator/reader/library source hashes. Appending unrelated observations does not invalidate existing blocks merely because the database file changes. Typed row chunks preserve booleans, nonfinite values and large integer identities. A changed figure style does not invalidate analysis; a changed estimator invalidates its affected blocks. `--force` recomputes extraction and derived blocks when raw data is present, or all derived blocks from the portable database when the raw volume is absent. Complete cache indexes are published only after their chunks commit; partial blocks are never reused. Cache hit/compute counts and logical derived-table hashes are recorded in `analysis_manifest.json`.

The canonical renderer in `evidence/figures.py` owns the model-repository figure family. Its model-owned `evidence/selected_figures.py` renders the manuscript-selected layouts from the same authenticated observations; no manuscript checkout is needed. Plotting renders previously analyzed statistics and performs no simulation or bootstrap resampling. The outcome panel retains every process in an initial-state group containing a near-consensus outcome, and variation panels retain signed corrections and leave-one-initial-out ranges.

Figure 1 retains four panels: finite-exposure schematic, node distribution, signed edge opinion-gap distribution, and energy histories. The independent `network_snapshot` task supplies one microscopic realization and its matched measure map from the same initial state. The gap is source minus target, s=x-y, projected from normalized edge-cell masses e=E/kbar, without smoothing or renormalization. The axis spans [-2,2], dotted guides mark +/-epsilon, and the central inset spans [-.075,.075] on the same density scale. This projection preserves gap observables but does not retain the full joint edge measure. `--network-dir` selects the matched snapshot tables; `--intuition-graph` remains a legacy field-source selector, and panel (a) remains the exposure schematic.

Figure 2 retains energy histories and update envelopes alongside its formal normalized energy-gap panels. Envelopes span the selected update curves on their declared comparison windows and are not confidence bands. Figure 3 retains the recommendation scan and release-area observables, with terminal-peak marker shapes and plateau-confirmation status. The selected `recommendation.pdf` uses HK and Deffuant rows and columns for node release areas, edge release areas and their original log ratio. Zero in the ratio column denotes equal node and edge areas; Random remains an ordinary comparison curve. Generic recommendation outputs retain separate confidence-radius layouts: `recommendation_absolute` shows the original log ratios and `recommendation_relative` shows differences from Random, where the equal-area line becomes minus the Random log ratio.

The earlier `matched` Figure 4 uses the all-process raw-energy and restricted-release-area layout described above. The supplementary `response_factors` layout distinguishes release contrasts from full-energy discrepancies, while `structure` and `variability` retain their population observables. Figure 5 uses a 2-by-3 grid with node and edge rows and columns for matched structure means, corrected conditional-mean CDF residuals, and those residuals divided by process variance W. Structure intervals bootstrap whole initial groups; residual shading shows leave-one-initial-out ranges. The structure boundaries and ratio reference at 1 are explained in the caption. Other-confidence population figures retain their separate structure and W/I summaries.

All newly rendered panels use a manuscript-width canvas (7.1 inches) with consistent 8-point axis/panel titles, 7-point ticks and 7-point legends. Other confidence radii, absolute areas, numerical controls, terminal W/I/B² and full population CDF times remain supplementary outputs, at the same typography. Each figure has PDF, PNG and a plain-text scientific caption; the manifest identifies the exact observation/table documents and renderer inputs. CSV readers and the few explicit figure-data CSV exports share `common.io.tables`; CSV is not the default observation or cache storage.

Population CDF norms use dx for node CDF and dx² for the joint directed-edge CDF. W/I/B² use balanced initial/process groups; negative corrected I/B² estimates are retained, MSE=W+B² and I=V_P+H+2C are distinct identities. Their shaded ranges are leave-one-initial-out sensitivities, not 95% confidence intervals. Structure panels use exploratory bootstrap of whole initial groups, retaining every process branch. Only saved observations/times are available offline; new unrecorded observables require the source data. Old summary-only exports must be upgraded by `analyze` once while their raw volume is available; plot never falls back to reading raw.

The final display pass uses 60% data/error/reference strokes, 55% filled-marker radii, 65% hollow-marker radii and 75% frame/tick strokes; Figure 1(a) is excluded. Legend samples receive the same scaling. Fonts and manuscript-size canvases stay fixed. Frozen supplementary vector assets can be restyled with the independent `evidence/vector_style.py` helper (optional `pypdf`), preserving text, page bounds, open data paths and marker centers. It does not restore retired plot generators.


## Full-state network snapshot and complete Figure 1

`network_snapshot` is a separate named design, outside the five-topic `main` aggregate, so existing frozen plans and their task counts remain unchanged. Its single HK Opinion4 task uses N=500, epsilon=.4, alpha=.02, q=.04, degree=15, recommendation count=10, tolerance=.4, steepness=4, initial seed=17000 and process seed=24000. New runs use the moving B241 map with 33-point quadrature, initialized from that exact empirical initial state. Existing frozen B161 plans remain readable and resumable. The observation window is tau<=120, with the node and edge-gap snapshots at tau=24. Checkpoints include identities, directed adjacency, float64 opinions, posts, recommender state and RNG streams. Native SMP array encoding is preserved in checkpoints; the compact transport codec stays separate. Existing matched observations can alternatively supply the complete figure without a new checkpoint run.

```sh
# Defaults to <model-root>/outputs/paper_theory/network_snapshot; no external disk.
python -m experiments.paper_theory plan --profile network_snapshot
python -m experiments.paper_theory run --profile network_snapshot
# Adjust placement as for the other tasks; --output-dir selects the CSV export.
python -m experiments.paper_theory run --profile network_snapshot --work-dir /local/snapshot-run --output-dir /local/snapshot-csv
# Reuse authenticated results and redraw the whole Figure 1, without a solver.
python -m experiments.paper_theory plot --profile network_snapshot --run-dir /local/snapshot-run --output-dir /local/figures
# Integrate the complete new Figure 1 into figures from a frozen main CSV bundle.
python -m experiments.paper_theory plot --run-dir /local/main-csv --network-dir /local/snapshot-csv --output-dir /local/paper-figures
# Reuse an authenticated SQLite matched micro/pair bundle, analyze and render Figure 1.
python -m experiments.paper_theory.evidence.network_snapshot from-bundle --source-bundle /path/to/matched-analysis --output-dir /path/to/figure1-export --horizon 120
```

The matched-bundle route verifies the common initial state, retains native moving observations and source identities, and recomputes each energy reference after restricting observations to tau<=120. It needs the recorded tau=24 fields and energy coverage through tau=120; it does not produce a full-state graph checkpoint.

A default run writes `checkpoints/`, one native record under `micro/raw/`, a verified build/run manifest, the portable `analysis/` CSV bundle, and `figures/intuition.{pdf,png,txt}`. `analyze` reads the full checkpoint; `plot` authenticates only local CSV and manifests and can run after the raw checkpoint directory is disconnected. Plotting neither launches nor silently regenerates a simulation. Raw records/checkpoints stay in ignored outputs; publication assets and provenance belong in the paper repository. The figure manifest records the independent Figure 1 inputs separately from the frozen main-batch inputs. `--horizon` can shorten the independent task to a positive multiple of .02; its snapshot time is min(24, horizon).


## Analytical manuscript illustrations

```sh
python -m experiments.paper_theory illustrate --output-dir /external/theory-figures
```

Use `--illustration finite-exposure` for the exact example or `--illustration rewiring-eligibility` for Figure S2. Both run from the source design without observations, a solver or the manuscript checkout. The [figure inventory](../../docs/manuscript-figures.md) maps each asset to its producer.

Figure S2 writes `list_lengths.pdf` and `list_lengths.png`. Color denotes the total length (10, 25, 50 or 100). Solid and dashed lines give the 3:2 and 2:3 allocations of neighbor and recommendation slots. Panel (a) varies recommendation concordance. Panels (b–d) fix it at .3 while varying neighbor discordance. Multiplying the last two coefficients by r gives removal rates per unit tau.

`illustrations/finite_exposure.py` is the maintained implementation of the supplementary four-panel finite-exposure example and writes `finite_exposure.{pdf,png}` through `common.plotting.figures.save`. Its exact enumeration, eight calculation/display functions, constants and style were checked against the duplicate paper-side `artifacts/plot_theory_k_j_illustration.py` before that script was removed. `illustrations/sources.json` retains the historical source identities; rendering never reads those paper paths.
