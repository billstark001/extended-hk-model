# Generate the paper figures from no experiment data

Install this model repository and the public runtime dependencies described in [runtime-dependencies.md](runtime-dependencies.md). Use empty external work, analysis and figure directories. The manuscript repository and archived bundles are not inputs to the routes below. The [reproduction contract](reproduction-contract.md) defines the source-only policy and the distinction between a fresh repetition and the original historical observations.

## EHK manuscript and supplement

The [asset inventory](paper-ehk-figure-coverage.md) names the compiled assets; the following source routes cover them all. Run each named source design before measuring it. The standard measurement command is `python -m experiments.paper.analyze MODE --raw-root RAW --metadata-source record --origin NEW_ORIGIN --database PRIMARY.sqlite`. Use the actual analysis ID emitted by that measurement in subsequent commands. Every path in these commands is caller-selected and external.

| Asset group | Fresh source design and downstream owner |
|---|---|
| Figure 1, `mech_map_baseline_cmp` | [`figure1_design` and `plot_baseline`](../experiments/paper/mechanisms/pathway_formation/FIGURE1.md) |
| Combined Figure 2 schematic | [SVG editor and vector export](../experiments/paper/mechanisms/pathway_formation/illustrations/README.md), using the retained `config/paper-202605.json`; no experiment data required |
| Figure 3 (six heatmaps) and activity time | Run `python -m experiments.paper.run main_scan --run-dir RAW --smp-binary SMP --concurrency N`, measure `gradation` and render with [`main_scan.plot`](../experiments/paper/main_scan/README.md#current-figure-3-six-heatmaps) using the new origin and analysis ID. |
| Early activity and later opinion adjustment (Supplement S1.3) | Use the [activity collection](../experiments/paper/main_scan/activity_platform/README.md) for both `analyze` and [`fixed-windows`](../experiments/paper/main_scan/activity_platform/README.md#fixed-windows-through-update-128). Each accepts the same saved prefixes. |
| Main-scan index trajectories, Figure 5 and its raw bars | Reuse the same `gradation` statistics for [`main_scan.plot_trajectories`](../experiments/paper/main_scan/README.md) and [`network_structure`](../experiments/paper/mechanisms/network_structure/README.md). |
| Epsilon-selection figure | `confidence_boundary`; measure `epsilon`; [`confidence_boundary.plot`](../experiments/paper/sensitivity/confidence_boundary/README.md) |
| Closure-comparison figure | `closure_comparison`; measure `replicate`; [`network_structure.closure_comparison`](../experiments/paper/mechanisms/network_structure/README.md) |
| Complete revised Figure 4 | New `main_scan` observations/statistics, then model-owned bridge prepare/collect/analyze and [Figure 4 rendering](../experiments/paper/reposting/natural_evolution/FIGURE4.md) |
| Complete 512-path threshold comparison | New main-scan statistics, then [`pathway_metrics.selection`](../experiments/paper/validation/pathway_metrics/README.md) -> study prepare/collect -> report analyze |
| Two historical nine-arm recommendation figures | [`recommender_variants.study --design completed-20261120`](../experiments/paper/sensitivity/recommender_variants/README.md) -> bundle export -> variants-review prepare with the same design -> compose |
| Three staged-intervention figures | [`run staged` -> bundle export -> manuscript prepare -> compose](../experiments/paper/interventions/staged_switching/README.md); unreached declared stages are displayed explicitly |

The additional [history/reposting figure](../experiments/paper/reposting/history/README.md) has its own `prepare -> run -> analyze -> plot` route and all 1,728 source-defined tasks. No pilot selection table or previous results are required.

## Theory manuscript and technical notes

The source profile `manuscript_20261012` restores the historical 1,884-task scientific plan (828 measure and 1,056 microscopic tasks). It constructs the original plan fingerprint from source, without reading old data or Git history at execution. `manuscript_20261012_smoke` is its bounded execution check.

```powershell
python -m experiments.paper_theory plan --profile manuscript_20261012 --work-dir WORK
python -m experiments.paper_theory run --profile manuscript_20261012 --work-dir WORK --publish-dir PUBLISH --micro-root SMP_SOURCE --meso-root MESO_SOURCE --control-dir CONTROL --backend purego --concurrency N --phase run
```

Analyze the newly generated `WORK/evidence/manuscript_20261012` dataset using `python -m experiments.paper_theory analyze --run-dir DATASET --output-dir ANALYSIS`. Generate the separate source-defined `network_snapshot` profile in its own fresh work/publication directories and analyze it to `NETWORK_ANALYSIS`. Then:

```powershell
python -m experiments.paper_theory plot --run-dir ANALYSIS --network-dir NETWORK_ANALYSIS --output-dir FIGURES
python -m experiments.paper_theory illustrate --output-dir FIGURES
```

These routes cover the five theory main figures, three selected supplementary figures, numerical controls, and three analytical illustrations; technical notes reuse the recommendation figure. The restored historical design is separate from the revised current `main` design. Actual runtime versions and new producer identities are recorded. Fresh repetitions retain their actual outcomes and are not required to reproduce the historical six near-consensus observations.

The [theory study guide](../experiments/paper_theory/README.md) documents runtime binding, recovery and portable table exports. Existing-data redraw commands in [manuscript-figures.md](manuscript-figures.md) remain optional reuse routes.

The revised microscopic Figure 5 has a separate current source design: Random, Opinion4 and Structure4 at N=250/500/1000/2000/4000, both HK and Deffuant, four initial states and four conditional processes. It uses the EHK natural stop with a physical cap of 20,000 rounds. Generate it from empty external directories, then analyze and plot through the registered publication layout:

```powershell
python -m experiments.paper_theory plan --profile population_micro --where epsilon=0.4 --work-dir MICRO_WORK
python -m experiments.paper_theory run --profile population_micro --where epsilon=0.4 --work-dir MICRO_WORK --publish-dir MICRO_EXPORT --micro-root SMP_SOURCE --meso-root MESO_SOURCE --concurrency N
python -m experiments.paper_theory analyze --run-dir MICRO_EXPORT --output-dir MICRO_ANALYSIS
python -m experiments.paper_theory plot --run-dir MICRO_ANALYSIS --figure population_release --plot-set epsilon=0.4 --output-dir FIGURES
```

The pure-micro design runs no mesoscopic tasks. Analysis supplies terminal opinion variance and excess concordance, own-observed-window node/edge release areas and processwise log area ratios. The renderer reads authenticated tables without consulting the original raw run or the manuscript checkout. See the study guide for explicit compact-CSV reuse of a completed cohort.

The current finite-step channel comparison is an independent source-defined experiment, outside the historical main plan:

```powershell
python -m experiments.paper_theory.evidence.channel_diagnostics plan --run-dir CHANNEL_RUN
python -m experiments.paper_theory.evidence.channel_diagnostics run --run-dir CHANNEL_RUN --micro-root SMP_SOURCE --meso-root MESO_SOURCE --concurrency N
```

It runs 90 physical settings for each of the fixed and moving B241 representations through tau=30, recording replacement and post-replacement budgets every opportunity. The run then creates authenticated compact analysis and `channel_diagnostics.pdf/png/txt`. Separate `analyze` and `plot` actions support verified existing audits and offline rendering, as documented in the study guide.

## Moving-measure integration and finite-account event gates

Experiments use scientific topic profiles and independent execution parts, rather than dated solver rerun profiles. The same topic may be run with either solver or any moving representation, and offline analysis may combine explicit inputs from multiple batches. See [composable experiments](composable-experiments.md) for parameter, filter and source selection.

Native supports, projected observations and sampled compression ledgers retain their scientific identities through portable export. A solver choice does not change microscopic task identity. Independent continuum initial laws are not relabeled as identical finite-account initial states.

The account-candidate reference runs without a solver or data files:

```powershell
python -m experiments.paper_theory.evidence.finite_accounts
```

It separates iid slots, self exclusion, followee exclusion, and weighted sampling without replacement. The N500 single-center example and exact small account lists check candidate depletion and distinct accounts with equal opinions. This reference changes a candidate law; it is not a production finite-N rho/E model.

The bounded actual-microscopic event pilot creates its own initial states, binds current SMP/mesoscopic/adapter sources, and stores bulk observations in a fresh caller-selected directory:

```powershell
python -m experiments.paper_theory.evidence.micro_outcome_pilot --directory EVENT_RUN --meso-root MESO_SOURCE --micro-root SMP_SOURCE
```

Defaults are N24, degree3, kR4, alpha=.2, r2, tau20, three initial laws, HK/DD, two full initial states and four conditional processes: 48 microscopic paths. Each path records exact extrema and the largest all-account sorted gap at every opportunity. The event is strict diameter<.01. Updates retain the actual SMP self/followee exclusions and weighted lists. The observation protocol leaves stepping and the fixed horizon unchanged. `summary.json` reports conditional probabilities, equal-weight initial-state probabilities, event times, restricted means, separated certificates and administrative censoring. This is a small workflow/scientific toy check, not a population phase diagram. A supplied `--binary` requires a frozen source/backend/binary `manifest.json` beside it.

For independently supplied actual-account paths, the generic outcome analyzer accepts JSON containing `protocol` and `paths`:

```powershell
python -m experiments.paper_theory.evidence.outcomes PATHS.json --output OUTCOMES.json
```

The protocol names `horizon`, `delta`, `epsilon`, `bounded_convex_updates` and `every_opportunity_observed`. Each path supplies `times`, complete `opinions` at those times, `initial`, `process`, and `terminal_reason`. Sparse observations retain interval event times. State-triggered early stops are incomplete; failures remain failures. The summary retains identification bounds instead of treating these as independent administrative censoring. Only an explicitly valid bounded convex-update model can use a strict all-account gap>epsilon as a permanent-separation certificate. First-passage analysis rejects sparse samples from a model without the bounded monotone contract: history or noise can produce an unobserved early crossing and return, so adjacent samples do not bound the true first passage. Such a model must record every opportunity. Declared bounded paths and microscopic extrema are checked for nonincreasing diameter, nested opinion hulls, and incompatible separation/consensus events. The arithmetic validation allowance is fixed at 32 float64 machine epsilons (about 7.11e-15 in opinion units); it does not relax the strict diameter or confidence-gap event comparisons.
