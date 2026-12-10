# Generate the paper figures from no experiment data

Install this model repository and the public runtime dependencies described in [runtime-dependencies.md](runtime-dependencies.md). Use empty external work, analysis and figure directories. The manuscript repository and archived bundles are not inputs to the routes below. The [reproduction contract](reproduction-contract.md) defines the source-only policy and the distinction between a fresh repetition and the original historical observations.

## EHK manuscript and supplement

The [asset inventory](paper-ehk-figure-coverage.md) names the compiled assets; the following source routes cover them all. Run each named source design before measuring it. The standard measurement command is `python -m experiments.paper.analyze MODE --raw-root RAW --metadata-source record --origin NEW_ORIGIN --database PRIMARY.sqlite`. Use the actual analysis ID emitted by that measurement in subsequent commands. Every path in these commands is caller-selected and external.

| Asset group | Fresh source design and downstream owner |
|---|---|
| Figure 1, `mech_map_baseline_cmp` | [`figure1_design` and `plot_baseline`](../experiments/paper/mechanisms/pathway_formation/FIGURE1.md) |
| Combined Figure 2 schematic | [SVG editor and vector export](../experiments/paper/mechanisms/pathway_formation/illustrations/README.md), using the retained `config/paper-202605.json`; no experiment data required |
| Main-scan Figure 3, activity time, index trajectories, Figure 5 and its raw bars | `python -m experiments.paper.run main_scan --run-dir RAW --smp-binary SMP --concurrency N`; measure `gradation`; render [`main_scan`](../experiments/paper/main_scan/README.md) and [`network_structure`](../experiments/paper/mechanisms/network_structure/README.md) |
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
