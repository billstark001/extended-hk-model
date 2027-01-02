# Manuscript figures without the manuscript checkout

For a researcher with no prior data, use the [fresh-generation map](fresh-reproduction.md). The historical bundle commands below are optional reuse routes, not the only way to construct the figures. The model's [reproduction contract](reproduction-contract.md) requires source-defined generation and keeps all generated data external.

EHK and theory workflows render from selected scientific inputs into a caller-selected output directory without reading the paper checkout. The inventory also records the frozen selected recommendation combination and lifted terminal-prediction asset, with their reproduction limits described below. Technical notes share `theory/figs/recommendation.pdf`.

Main figures live in `{ehk,theory,lifted}/figs/`, supplementary figures in the corresponding `*_supp/figs/`, and table data in `tables/`. Table environments and captions remain in manuscript text. The study guides below define the current producers and input contracts. Asset stems carry no figure/table marker, number or date; original observation and protocol identities stay unchanged.

## Data and execution boundaries

Observed plot data, native collections, certificates and frozen results belong under `E:/ResearchData`, or another explicitly supplied external data directory. Do not add them to this repository. Code, fixed scientific designs, layout configuration and source/hash inventories belong here. Synthetic regression fixtures are generated in temporary directories.

Rendering old observations preserves their generating protocol. Moving code or data does not repair an old runtime or authorize resuming a collection under a new scientific identity. Keep the original protocols and authenticated inputs with the external data. Existing final PDFs are not used in place of renderers.

## EHK

The [EHK coverage guide](paper-ehk-figure-coverage.md) maps every compiled EHK asset, plus the simulator-comparison draft, to its model entry point and input contract. It includes the historical 496-task recommendation layout as well as the current experiments; the new recommendation protocol does not replace the historical reader.

The migrated [fixed-subset workflow](../experiments/paper/reposting/natural_evolution/fixed_subset/README.md) additionally preserves earlier cohort certificates, common-window p contrasts, whole-epoch episode checks, distributions and time curves. These are separate from the six-point Figure 4 protocol. Validated interactive measurements import `ehk.micro.measurement` and reuse the canonical probe runtime.

## Theory and technical notes

| Compiled asset | Model producer | Inputs |
|---|---|---|
| `intuition.pdf` | `experiments.paper_theory plot` | Authenticated main analysis bundle and separate `network_snapshot` bundle |
| `matched.pdf` (earlier layout) | `experiments.paper_theory plot --figure matched` | Main analysis bundle, including `matched_curves` and `conditional_means` |
| `matched_relaxation.pdf` (six-panel comparison) | `experiments.paper_theory plot --figure matched_relaxation` | Dedicated matched relaxation analysis. A compatible independent recommendation scan supplies the optional uniform reference in (a). |
| `microscopic_relaxation.pdf` (Figure 4) | `experiments.paper_theory plot --figure microscopic_relaxation` | Four microscopic starts, paired whole-process intervals and signed loss moments through K=H. |
| `prediction_errors.pdf` | `experiments.paper_theory plot --figure prediction_errors --benchmark-dir <matched-analysis>` | [Full-window comparison](../experiments/paper_theory/README.md#full-window-figure-4-and-prediction-errors) above, independent two-state moving-support benchmark below. |
| `scaling.pdf` | Same command | Main analysis bundle |
| `recommendation.pdf` | Same command; `evidence.selected_figures` combines areas and original log ratios for the frozen manuscript plan; also used by technical notes | Main analysis bundle |
| `population.pdf` | `experiments.paper_theory plot --figure population_release`; `evidence.population_release_figures` | Current pure-micro `population_micro` analysis at epsilon=.4; authenticated process, initial-group and mean/SEM tables |
| `response_factors.pdf` | Same command; `evidence.selected_figures` | Authenticated release-clock contrasts and all-process `conditional_energy_gaps` |
| `structure.pdf`, `variability.pdf` | Same command; `evidence.selected_figures` | Frozen manuscript tables authenticated by the main bundle |
| `numerical_controls.pdf` | Same command, under `supplementary/` | Main analysis bundle; the optional `evidence.vector_style.restyle` helper preserves the older frozen-vector display treatment |
| `channel_diagnostics.pdf` | `experiments.paper_theory.evidence.channel_diagnostics plot` | Authenticated fixed/moving B241 channel analysis; source-only `plan/run` or explicit analysis of two completed budget audits |
| `finite_exposure.png` | `experiments.paper_theory illustrate --illustration finite-exposure` | Exact fixed finite-list example in source; no observed data |
| `list_lengths.pdf` (S2) | `experiments.paper_theory illustrate --illustration rewiring-eligibility` | Eight list configurations on four shared axes using `theory.exposure.at_least_one`. No trajectory data required. |
| `rewiring_eligibility.pdf` (S5, manuscript `rewiring_predictions.pdf`) | `experiments.paper_theory plot --figure rewiring_eligibility` | Observed microscopic lists and all three moving predictions from the [matched relaxation design](../experiments/paper_theory/README.md#matched-relaxation-and-rewiring-eligibility). |

The selected paper asset `theory/figs/recommendation.pdf` has HK and Deffuant rows and columns for node areas, edge areas and their original log ratio. Zero in the ratio column denotes equal node and edge areas; Random is an ordinary comparison curve. For the frozen manuscript plan, `experiments.paper_theory plot` writes this combined layout through `evidence.selected_figures`. It also retains the generic `recommendation_absolute.pdf` and `recommendation_relative.pdf`, each with confidence-radius columns.

Formal energy-discrepancy panels use normalized L1: `integral_0^T |U-U_ref| d(tau) / (T U_ref(0))`, separately for node and edge energy. The statistic uses full energy curves without subtracting a fitted terminal plateau. Tables and interval bounds store fractions; percentage displays alone multiply by 100. The default `pair_max_last_value` policy sets T to the later of the two recorded endpoints and holds the shorter curve at its last recorded value. Tables and plot metadata retain T, both actual endpoints, held durations and coverage/normalization statuses; a held tail is an explicit approximation rather than observed evolution. Nonpositive initial reference energy leaves the normalized discrepancy undefined.

Figure 2 (`scaling`) and Figure S3 (`numerical_controls`) use this discrepancy. S3 combines same-peak and different-peak comparisons within each panel: the former use a magnitude gradient, and the latter use fixed purple without a gradient while retaining numerical values. Structure4 is above Opinion4, columns retain all three confidence radii, and the five rows B81/B161/B321/Q9/dt0.5 omit the B241/Q33/dt1 reference. Compact axis abbreviations are expanded in the caption. Peak agreement uses the actual recorded endpoints, independently of any energy-curve extension.

The earlier Figure 4 (`matched`) retains the original layout with node and edge raw-energy rows across HK/initial0, HK/initial1, Deffuant/initial0 and Deffuant/initial1, then node and edge restricted-release-area panels. All recorded microscopic processes within each initial state contribute to the mean and pointwise bands; the figure does not stratify by terminal peak count. The bottom panels show microscopic areas and conditional bootstrap intervals once, together with fixed and moving deterministic areas in scaled-time units. Both methods use the same verified microscopic source and have a shared bottom legend. Source, initial-state and process identities remain explicit in the area export; terminal-peak and normalized-L1 tables are separate scientific diagnostics. The last two `response_factors` panels continue to use normalized L1, independently of this release-time comparison.

Figure 1(d), Figure 3 (`recommendation`) and their release-time supplementary figures retain their existing definitions because release time is their scientific target. In `response_factors`, panels a,b likewise retain the Opinion4/Random release-area contrasts; panels c,d use normalized L1 against the all-process conditional microscopic mean, without terminal-peak selection. Their thin intervals bootstrap whole mean curves, whereas the dark ranges span selected configuration point estimates rather than confidence intervals. Release-clock tables remain available as distinct scientific diagnostics and are not used as substitutes for the formal energy discrepancy.

The frozen manuscript main bundle identifies dataset `20261012_040418_paper_8arWRU`, plan fingerprint `7601b36253f6510e794abd24bfdabee9f19af00b2ae08829f31e30efecaf2cef`. The renderer authenticates `plan.json`, `data_manifest.json`, `analysis_manifest.json`, `report.json` and the tables. The separate snapshot bundle also retains its `network_manifest.json`. Input identities are checked by the readers; a matching directory name alone does not authenticate a bundle. The historical `structure` and `variability` supplementary layouts remain bound to this plan; current selected profiles retain their own frozen scientific plans.

New theory exports and composed analyses store observations, losslessly compressed native arrays, derived tables and incremental analysis artifacts in one `experiment.sqlite` per experiment directory. The small plan, provenance, report and manifest files identify the selected scientific data and logical table hashes. Current scaling, recommendation, matched and numerical-control layouts read that database directly; no per-record CSV tree or filesystem artifact cache is required.

Authenticated historical CSV bundles remain readable. Their CSV payloads use UTF-8 and portable relative names; declared schema-1 Windows separator/staging-path references are resolved only to authenticated local payloads. Readers neither rewrite the original manifest nor reopen historical source paths. The independent `network_snapshot` task retains its documented checkpoint-to-CSV route, and explicit figure-data CSV exports use shared utilities. Reports and figure captions are written as UTF-8.

```powershell
$Python = './.venv/Scripts/python.exe'
$TheoryBundle = 'E:/ResearchData/theory/main-analysis'
$NetworkBundle = 'E:/ResearchData/theory/network-snapshot-analysis'
$FigureOutput = 'E:/ResearchData/theory/redrawn-figures'
& $Python -B -m experiments.paper_theory plot `
  --run-dir $TheoryBundle --network-dir $NetworkBundle --output-dir $FigureOutput
& $Python -B -m experiments.paper_theory illustrate --output-dir $FigureOutput
```

These are caller-selected example locations. Named-topic regression tests create synthetic observations, verify portable analysis and plotting, and disconnect the raw source volume to check the read boundary. Analytical illustrations use their fixed source designs independently of observed data.

If the tables must be recreated, use authenticated frozen raw observations:

```powershell
& $Python -B -m experiments.paper_theory analyze `
  --run-dir 'E:/ResearchData/theory/frozen-original-dataset' `
  --output-dir $TheoryBundle
```

This regenerates analysis from the saved plan. Starting a new current `main` campaign does not reproduce the older manuscript batch. See the [theory study guide](../experiments/paper_theory/README.md) for the complete bundle contract, export, generation and frozen-data support.

For a new repetition with no archived observations, select the restored `manuscript_20261012` source profile instead. It constructs the original 1,884-task plan exactly and records the actual runtime used by the new run. The [fresh-generation map](fresh-reproduction.md) also generates the separate network-snapshot input. The selected layout no longer requires the historical sample's exact count of six near-consensus outcomes.

## Lifted

The draft uses `lifted/figs/go_base_terminal_prediction.pdf`. Its retained publication script is `artifacts/go_mesoscopic_results/generate.py` in the paper repository; the model library supplies the lifted runtime. Current `experiments.paper_lifted` workflows retain their independent input and output contracts.

## Independence checks

The guard launcher rejects `paper_api` imports and every file open, directory listing or scan of a directory named `extended-hk-model-paper`, before importing the target renderer:

```powershell
& $Python -B tests/experiments/figure_coverage/run_without_manuscript.py `
  experiments.paper_theory illustrate --output-dir $FigureOutput
```

The same launcher is used for actual EHK redraws from external data. New tests cover the migrated measurements, fixed-subset certificates and analyses, historical recommendation input schemas, portable output manifests and analytical illustrations. The paper checkout and its stashes are not modified by rendering.

## Archived pilot

The old revision-5 stash `8de79b44b9329b5c4f967e15087ccf83d72e1345` is archived at `E:/ResearchData/archives/extended-hk-model-paper/20261202/stash-8de79b4.bundle`. Its neighbouring `manifest.json` records the bundle SHA-256 and all 40 original untracked files. The complete bundle was fetched into an empty bare repository and its object connectivity checked. No new commit was created, and the original stash was retained.
