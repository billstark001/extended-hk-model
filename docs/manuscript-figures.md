# Manuscript figures without the manuscript checkout

For a researcher with no prior data, use the [fresh-generation map](fresh-reproduction.md). The historical bundle commands below are optional reuse routes, not the only way to construct the figures. The model's [reproduction contract](reproduction-contract.md) requires source-defined generation and keeps all generated data external.

EHK and theory workflows render from selected scientific inputs into a caller-selected output directory without reading the paper checkout. The inventory also records the frozen selected recommendation combination and lifted terminal-prediction asset, with their reproduction limits described below. Technical notes share `theory/figs/recommendation.pdf`.

[`manuscript-figures.json`](manuscript-figures.json) records the compiled figure inventory at manuscript revision `0145aac`: 16 EHK assets, 12 theory assets and 1 lifted asset. Main figures live in `{ehk,theory,lifted}/figs/`, supplementary figures in the corresponding `*_supp/figs/`, and table data in `tables/`. Table environments and captions remain in manuscript text. Asset stems carry no figure/table marker, number or date; original observation and protocol identities stay unchanged.

## Data and execution boundaries

Observed plot data, native collections, certificates and frozen results belong under `E:/ResearchData`, or another explicitly supplied external data directory. Do not add them to this repository. Code, fixed scientific designs, layout configuration and source/hash inventories belong here. Synthetic regression fixtures are generated in temporary directories.

Rendering old observations preserves their generating protocol. Moving code or data does not repair an old runtime or authorize resuming a collection under a new scientific identity. Keep the original protocols and authenticated inputs with the external data. Existing final PDFs are not used in place of renderers.

## EHK

The [EHK coverage guide](paper-ehk-figure-coverage.md) maps every compiled EHK asset, plus the simulator-comparison draft, to its model entry point and input contract. It includes the historical 496-task recommendation layout as well as the current experiments; the new recommendation protocol does not replace the historical reader.

The migrated [fixed-subset workflow](../experiments/paper/reposting/natural_evolution/fixed_subset/README.md) additionally preserves earlier cohort certificates, common-window p contrasts, whole-epoch episode checks, distributions and time curves. These are separate from the six-point Figure 4 protocol. Validated interactive measurements import `ehk.micro.measurement` and reuse the canonical probe runtime.

## Theory and technical notes

| Compiled asset | Model producer | Inputs |
|---|---|---|
| `intuition.pdf` | `experiments.paper_theory plot` | Authenticated main CSV bundle and separate `network_snapshot` bundle |
| `matched.pdf` | Same command; frozen selected layout | Main CSV bundle, including matched curves and conditional areas |
| `scaling.pdf` | Same command | Main CSV bundle |
| `recommendation.pdf` | Frozen selected combined layout, also used by technical notes; current generic renderer does not reproduce this layout | Main CSV bundle |
| `population.pdf` | Same command | Main CSV bundle |
| `response_factors.pdf`, `structure.pdf`, `variability.pdf` | Same command; `evidence.selected_figures` | Frozen manuscript tables authenticated by the main bundle |
| `numerical_controls.pdf` | Same command, under `supplementary/` | Main CSV bundle; the optional `evidence.vector_style.restyle` helper preserves the older frozen-vector display treatment |
| `finite_exposure.png` | `experiments.paper_theory illustrate --illustration finite-exposure` | Exact fixed finite-list example in source; no observed data |
| `rewiring_eligibility.png`, `rewiring_eligibility_2to3.png` | `experiments.paper_theory illustrate --illustration rewiring-eligibility` | Fixed list designs and canonical `theory.exposure.at_least_one`; no observed data |

The selected paper asset `theory/figs/recommendation.pdf` has HK and Deffuant rows and node-area, edge-area and Random-relative response columns. The current `experiments.paper_theory plot` renderer instead writes `recommendation_absolute.pdf` and `recommendation_relative.pdf`, each with confidence-radius columns. These generic outputs preserve their respective calculations and do not replace the selected combined publication layout.

The frozen manuscript main bundle identifies dataset `20261012_040418_paper_8arWRU`, plan fingerprint `7601b36253f6510e794abd24bfdabee9f19af00b2ae08829f31e30efecaf2cef`. The renderer authenticates `plan.json`, `data_manifest.json`, `analysis_manifest.json`, `report.json` and the tables. The separate snapshot bundle also retains its `network_manifest.json`. Input identities are checked by the readers; a matching directory name alone does not authenticate a bundle. The selected supplementary layouts are bound to this historical plan, not the revised 1794-task plan.

Portable CSV exports use UTF-8 and POSIX relative names on every platform. The readers also accept authenticated schema-1 Windows separator/staging-path references by resolving only declared local payloads and verifying their hashes; they do not rewrite the original manifest or reopen its historical source paths. Reports and figure captions are written as UTF-8.

```powershell
$Python = './.venv/Scripts/python.exe'
$TheoryBundle = 'E:/ResearchData/theory/main-analysis'
$NetworkBundle = 'E:/ResearchData/theory/network-snapshot-analysis'
$FigureOutput = 'E:/ResearchData/theory/redrawn-figures'
& $Python -B -m experiments.paper_theory plot `
  --run-dir $TheoryBundle --network-dir $NetworkBundle --output-dir $FigureOutput
& $Python -B -m experiments.paper_theory illustrate --output-dir $FigureOutput
```

These are caller-selected example locations, not evidence that the historical theory batch is mounted there. The original full theory bundle was not available on this machine during this migration. The named-topic regression tests exercise portable analyze/plot with synthetic records and disconnect their source volume. The analytical illustrations were rendered and visually checked here. No new scientific simulation was launched.

If the tables must be recreated, use authenticated frozen raw observations:

```powershell
& $Python -B -m experiments.paper_theory analyze `
  --run-dir 'E:/ResearchData/theory/frozen-original-dataset' `
  --output-dir $TheoryBundle
```

This regenerates analysis from the saved plan. Starting a new current `main` campaign does not reproduce the older manuscript batch. See the [theory study guide](../experiments/paper_theory/README.md) for the complete bundle contract, export, generation and frozen-data support.

For a new repetition with no archived observations, select the restored `manuscript_20261012` source profile instead. It constructs the original 1,884-task plan exactly and records the actual runtime used by the new run. The [fresh-generation map](fresh-reproduction.md) also generates the separate network-snapshot input. The selected layout no longer requires the historical sample's exact count of six near-consensus outcomes.

## Lifted

The draft uses `lifted/figs/go_base_terminal_prediction.pdf`. Its retained publication script is `artifacts/go_mesoscopic_results/generate.py` in the paper repository; the model library supplies the lifted runtime. This historical frozen asset is included in the inventory, while current `experiments.paper_lifted` workflows retain their independent input and output contracts.

## Independence checks

The guard launcher rejects `paper_api` imports and every file open, directory listing or scan of a directory named `extended-hk-model-paper`, before importing the target renderer:

```powershell
& $Python -B tests/experiments/figure_coverage/run_without_manuscript.py `
  experiments.paper_theory illustrate --output-dir $FigureOutput
```

The same launcher is used for actual EHK redraws from external data. New tests cover the migrated measurements, fixed-subset certificates and analyses, historical recommendation input schemas, portable output manifests and analytical illustrations. The paper checkout and its stashes are not modified by rendering.

## Archived pilot

The old revision-5 stash `8de79b44b9329b5c4f967e15087ccf83d72e1345` is archived at `E:/ResearchData/archives/extended-hk-model-paper/20261202/stash-8de79b4.bundle`. Its neighbouring `manifest.json` records the bundle SHA-256 and all 40 original untracked files. The complete bundle was fetched into an empty bare repository and its object connectivity checked. No new commit was created, and the original stash was retained.
