# EHK figure reproduction without the manuscript repository

The [fresh-generation map](fresh-reproduction.md) supplies a route from empty data directories for every asset below. The historical redraw validations in this inventory describe optional data reuse. In particular, the source-only nine-arm sensitivity profile, complete 512-path selection generator and explicit unreached staged-case panels close the former archived-data-only gaps.

All EHK manuscript and supplementary figure sources belong to this model repository. The [asset inventory](manuscript-figures.md) enumerates the files included by the current EHK TeX tree. The paths below use the manuscript and supplement asset directories; the validation column retains the scope of the earlier reproduction audit.

Scientific observations, plotting caches, bundles, databases and rendered outputs stay outside Git in external storage such as `E:/ResearchData` or ignored local output directories. The model keeps executable renderers, scientific designs and publication layout configurations. Data paths are explicit inputs; a sibling manuscript checkout is never a default input. Historical paths inside authenticated provenance are identities, not paths the renderers need to open.

Python module names in the table are relative to `experiments.paper`; invoke them with `python -m experiments.paper.MODULE --help`. The SVG schematic has its own Node build/export commands in the linked guide. Statistics figures accept explicit `--database`, `--origin`, `--analysis-id` and `--output`; Figure 5 and raw bars also require a declared `--cutoff`. Multiple inputs/origins must be selected explicitly rather than inferred by joining available files.

| EHK asset | Renderer | Required input | Validation scope |
|---|---|---|---|
| `ehk/figs/mech_map_baseline_cmp.pdf` | `mechanisms.pathway_formation.plot_baseline` | `--workspace` containing the two completed `figure1_design` cases | Renderer and existing scientific tests retained; full raw pair not available for a new real-data render in this audit |
| `ehk/figs/pathway_formation.pdf` | [SVG editor and `scripts/export.cjs`](../experiments/paper/mechanisms/pathway_formation/illustrations/README.md) | Model-owned `illustrations/config/paper-202605.json`; no experiment data | 2026-12-10 adopted combined Figure 2; deterministic SVG layout and direct vector PDF export, checked in the browser and compiled manuscript |
| `ehk/figs/grad_and_pol_trad_index.pdf` | [`main_scan.plot`](../experiments/paper/main_scan/README.md#current-figure-3-six-heatmaps) | Saved `gradation` statistics with `--history-scope original-design` | Six heatmaps from 36,854 available runs across three batches. Panels d–f retain runs with one terminal opinion peak. Only the [historical seven-panel layout](../experiments/paper/main_scan/README.md#historical-figure-3-seven-panels) uses `main_scan.figure3` and initial calibration. |
| `ehk/figs/cluster_and_retweet_revised.pdf` | `reposting.natural_evolution.plot_cluster_and_repost_revised --compact` | Maintained bridge schematic, explicit original-scan statistics and authenticated six-point bridge analysis | Formal four-panel composition: schematic, O/P stock and continuity, terminal peaks; 36,854 original runs and 575/576 authenticated bridge records. Full six-panel analysis and policy supplement retained |
| `ehk/figs/grad_index_interpret.pdf` | `mechanisms.network_structure.formation_features` | Canonical `gradation` statistics; activity at kh0, including absolute event time; PbS/SbP closure panels with Structure kh0 and Opinion kh0/2/6 | 2026-12-07 revision: 18,429 kh0 activity runs and all 36,854 closure runs; mean/SD recombination and independent SQL checks |
| `ehk_supp/figs/eps_select.pdf` | `sensitivity.confidence_boundary.plot` | Canonical `epsilon` statistics | Full CLI rendered synthetic statistics under guard; available canonical real-data databases contain only `gradation`, so no real-data render claimed |
| `ehk_supp/figs/pathway_metrics.pdf` | `validation.pathway_metrics.report export` | Explicit completed report SQLite and report ID | Guarded real-data export of completed 512-task report; emitted basename `comparison.pdf` |
| `ehk_supp/figs/p_active_step.pdf` | `main_scan.plot` | Same `gradation` statistics | Guarded real-data render with main scan |
| `ehk_supp/figs/p_h_index_trajectory.jpg` | `main_scan.plot_trajectories` | Same saved adaptive `gradation` trajectories | Guarded real-data render on 24,566 data2/data3 runs; JPG/PDF/PNG and caption generated |
| `ehk_supp/figs/grad_index_interpret_raw.pdf` (historical) | `mechanisms.network_structure.plot_raw` | Same `gradation` statistics and declared cutoff | Historical audit on 24,566 data2/data3 runs; current full-scan history comparisons are in Figure 5e,f |
| `ehk_supp/figs/history_reposting.pdf` | `reposting.history` | Selected-grid history/reposting experiment and authenticated analysis tables | 1,728 trajectories across six shared-initial-state blocks; original five-panel figure used directly |
| `ehk_supp/figs/replicate_zignani.pdf` | `mechanisms.network_structure.closure_comparison` | Canonical `replicate` statistics | Full CLI rendered synthetic statistics under guard; no canonical real `replicate` dataset available in this audit |
| `ehk_supp/figs/variants_summary.pdf` | `sensitivity.recommender_variants.variants_review compose` | External schema-1 plot input and matching layout | Guarded real-data render; old 496-task bundle also regenerated with exact saved observations and contrast values |
| `ehk_supp/figs/variants_cells.pdf` | Same variants module | Same external schema-1 input/layout | Guarded real-data render of all five historical contrasts |
| `ehk_supp/figs/staged_policy_effects.pdf` | `interventions.staged_switching.manuscript compose` | External staged plot input and layout | Guarded real-data render; old 496-task bundle regenerated with exactly equal panel observations and coverage |
| `ehk_supp/figs/staged_bridge_effects.pdf` | Same staged module | Same external staged input/layout | Guarded real-data render |
| `ehk_supp/figs/staged_intervention_cases.pdf` | Same staged module | Same external staged input/layout | Guarded real-data render |
| `ehk_supp/figs/simulator_version_comparison.pdf` | `validation.simulator_audit.figures.paper_comparison` | Explicit `--dataset` completed audit and `--case-review` certified endpoint opinions | Guarded real-data render: 768 March/current pairs, 96 cells, 8 seed blocks |

Figure 2 is maintained in the [SVG schematic source directory](../experiments/paper/mechanisms/pathway_formation/illustrations/README.md). A build produces one self-contained offline editor; the retained paper configuration selects master seed 202605 and SbP sub-seed 5. SVG and PDF exports share the same drawing commands, embedded fonts and configuration. The five network states are mechanism illustrations rather than simulation observations. The same tool supplies Figure 4(a1–a4); the Figure 4 renderer combines that vector schematic with the three statistical panels.

## Rebuild historical recommendation plotting inputs

The [staged publication configuration](../experiments/paper/interventions/staged_switching/frozen_20261120/README.md) and [implementation-comparison configuration](../experiments/paper/sensitivity/recommender_variants/frozen_20261120/README.md) give complete preparation and composition commands. Their real plotting inputs are under `E:/ResearchData/ehk/reproduction/20261202/`, separate from model Git. Source SQLite bundles are under `E:/ResearchData/ehk/recommendation/20261127-old/bundles/`.

Staged preparation reproduced all saved panel specifications and coverage exactly. Variants preparation with `--design completed-20261120` reproduced the saved observations and all core factorial keys, sample counts and means exactly (maximum absolute mean difference zero). Old score noise `2` is not relabeled as the newer score-noise design. Current schema-2 preparation remains the default, and composition selects its scientific schema from the input.

## Runtime independence verification

Run any figure command through the guard from the model repository:

```powershell
& .venv/Scripts/python.exe tests/experiments/figure_coverage/run_without_manuscript.py `
  experiments.paper.interventions.staged_switching.manuscript compose `
  --directory E:/ResearchData/ehk/reproduction/20261202/staged-20261120 `
  --output E:/ResearchData/ehk/reproduction/20261202/staged-rendered
```

Before importing the renderer, the launcher installs an audit hook rejecting `open`, `listdir` and `scandir` against any `extended-hk-model-paper` path, including Windows separators and case variants. An import finder rejects `paper_api` and its submodules. It accepts integer file descriptors normally. This validates runtime file access, beyond a source-text search. Tests use small synthesized observations in temporary directories; real scientific data are not committed as test fixtures.

Real validation products from this audit live under `E:/ResearchData/ehk/reproduction/20261202/validation/`; the full Figure 4 and analytical theory redraws are under the neighbouring `verification/` directory. The original datasets and publication figures are not modified. Complete-file numerical regeneration is distinguished above from entries tested only on synthetic data or retained for unavailable external datasets.

The changed historical/current recommendation renderers passed their 20 existing targeted tests. Eight additional tests exercise the runtime access guard, separate-output manifests, compressed synthesized plot inputs, historical paired contrasts, and the two supplementary CLIs. A further 51 existing tests cover Figure 1 measurements/rendering, statistics selection, main-scan rendering, trajectory bounds and the pathway report. Real-data renders are supplementary verification, not committed scientific fixtures.
