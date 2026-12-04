# Manuscript figures without the manuscript checkout

For a researcher with no prior data, use the [fresh-generation map](fresh-reproduction.md). The historical bundle commands below are optional reuse routes, not the only way to construct the figures. The model's [reproduction contract](reproduction-contract.md) requires source-defined generation and keeps all generated data external.

All EHK and theory figure implementations live in this repository. Rendering requires the selected scientific inputs and an output directory; it never requires the paper repository. Lifted is a draft and is excluded from this 2026-12-02 migration. Technical notes reuse theory Figure 4.

[`manuscript-figures.json`](manuscript-figures.json) freezes the compiled figure inventory at manuscript revision `5204319`. Its manuscript-relative asset names identify outputs, not input locations: 17 EHK assets and 12 theory assets. The technical-note asset is already among the theory figures.

## Data and execution boundaries

Observed plot data, native collections, certificates and frozen results belong under `E:/ResearchData`, or another explicitly supplied external data directory. Do not add them to this repository. Code, fixed scientific designs, layout configuration and source/hash inventories belong here. Synthetic regression fixtures are generated in temporary directories.

Rendering old observations preserves their generating protocol. Moving code or data does not repair an old runtime or authorize resuming a collection under a new scientific identity. Keep the original protocols and authenticated inputs with the external data. Existing final PDFs are not used in place of renderers.

## EHK

The [EHK coverage guide](paper-ehk-figure-coverage.md) maps every compiled EHK asset, plus the simulator-comparison draft, to its model entry point and input contract. It includes the historical 496-task recommendation layout as well as the current experiments; the new recommendation protocol does not replace the historical reader.

The migrated [fixed-subset workflow](../experiments/paper/reposting/natural_evolution/fixed_subset/README.md) additionally preserves earlier cohort certificates, common-window p contrasts, whole-epoch episode checks, distributions and time curves. These are separate from the six-point Figure 4 protocol. Validated interactive measurements import `ehk.micro.measurement` and reuse the canonical probe runtime.

## Theory and technical notes

| Compiled asset | Model producer | Inputs |
|---|---|---|
| `figure_1_intuition.pdf` | `experiments.paper_theory plot` | Authenticated main CSV bundle and separate `network_snapshot` bundle |
| `figure_2_matched_v1.pdf` | Same command; frozen selected layout | Main CSV bundle, including matched curves and conditional areas |
| `figure_3_scaling.pdf` | Same command | Main CSV bundle |
| `figure_4_recommendation.pdf` | Same command; also used by technical notes | Main CSV bundle |
| `figure_5_population.pdf` | Same command | Main CSV bundle |
| `supp_response_factors.pdf`, `supp_structure.pdf`, `supp_variability.pdf` | Same command; `evidence.selected_figures` | Frozen manuscript tables authenticated by the main bundle |
| `numerical_controls.pdf` | Same command, under `supplementary/` | Main CSV bundle; the optional `evidence.vector_style.restyle` helper preserves the older frozen-vector display treatment |
| `theory_k_j_illustration_20261109.png` | `experiments.paper_theory illustrate --illustration finite-exposure` | Exact fixed finite-list example in source; no observed data |
| `rewiring_eligibility.png`, `rewiring_eligibility_2to3.png` | `experiments.paper_theory illustrate --illustration rewiring-eligibility` | Fixed list designs and canonical `theory.exposure.at_least_one`; no observed data |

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

## Independence checks

The guard launcher rejects `paper_api` imports and every file open, directory listing or scan of a directory named `extended-hk-model-paper`, before importing the target renderer:

```powershell
& $Python -B tests/experiments/figure_coverage/run_without_manuscript.py `
  experiments.paper_theory illustrate --output-dir $FigureOutput
```

The same launcher is used for actual EHK redraws from external data. New tests cover the migrated measurements, fixed-subset certificates and analyses, historical recommendation input schemas, portable output manifests and analytical illustrations. The paper checkout and its stashes are not modified by rendering.

## Archived pilot

The old revision-5 stash `8de79b44b9329b5c4f967e15087ccf83d72e1345` is archived at `E:/ResearchData/archives/extended-hk-model-paper/20261202/stash-8de79b4.bundle`. Its neighbouring `manifest.json` records the bundle SHA-256 and all 40 original untracked files. The complete bundle was fetched into an empty bare repository and its object connectivity checked. No new commit was created, and the original stash was retained.
