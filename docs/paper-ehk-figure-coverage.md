# EHK figure reproduction without the manuscript repository

The [fresh-generation map](fresh-reproduction.md) supplies a route from empty data directories for every asset below. The historical redraw validations in this inventory describe optional data reuse. In particular, the source-only nine-arm sensitivity profile, complete 512-path selection generator and explicit unreached staged-case panels close the former archived-data-only gaps.

All EHK manuscript and supplementary figure sources belong to this model repository. The [asset inventory](manuscript-figures.md) enumerates the 17 files included by the current EHK TeX tree. The simulator-comparison proposal is an additional eighteenth figure and is not yet included in that TeX tree.

Scientific observations, plotting caches, bundles, databases and rendered outputs stay outside Git under `E:/ResearchData`. The model keeps executable renderers, scientific designs and publication layout configurations. Data paths are explicit inputs; a sibling manuscript checkout is never a default input. Historical paths inside authenticated provenance are identities, not paths the renderers need to open.

The table uses module names relative to `experiments.paper`. Invoke each with `python -m experiments.paper.MODULE --help`. Statistics figures accept explicit `--database`, `--origin`, `--analysis-id` and `--output`; Figure 5 and raw bars also require a declared `--cutoff`. Multiple inputs/origins must be selected explicitly rather than inferred by joining available files.

| EHK asset | Renderer module | Required scientific input | Validation on 2026-12-02 |
|---|---|---|---|
| `fig/f_mech_map_baseline_cmp.pdf` | `mechanisms.pathway_formation.plot_baseline` | `--workspace` containing the two completed `figure1_design` cases | Renderer and existing scientific tests retained; full raw pair not available for a new real-data render in this audit |
| `fig/f_example_networks.pdf` | `mechanisms.pathway_formation.illustrations.plot` | Model-owned `illustrations/layout.json`; explicit graph/layout seed | Native offline PDF/SVG/PNG rendered under access guard; schematic regeneration, not byte-identical historical random graphs |
| `fig/f_grad_index_illust.pdf` | Same illustration module | Same configuration, preserving HTML Bezier points/tangents | Native offline PDF/SVG/PNG rendered under guard |
| `fig/f_grad_and_pol_trad_index.pdf` | `main_scan.plot` | Canonical `gradation` statistics | Guarded real-data render on 24,566 data2/data3 runs |
| `fig/f_cluster_and_retweet_revised.pdf` | `reposting.natural_evolution.plot_cluster_and_repost_revised` | Explicit original-scan statistics and authenticated six-point bridge analysis | Guarded real-data render of all six panels and policy supplement: 36,854 original runs and 575/576 authenticated bridge records |
| `fig/f_grad_index_interpret.pdf` | `mechanisms.network_structure.plot` | Canonical `gradation` statistics, original-design history scope, cutoff `.6` | Guarded real-data render on 24,566 data2/data3 runs |
| `fig/f_eps_select.pdf` | `sensitivity.confidence_boundary.plot` | Canonical `epsilon` statistics | Full CLI rendered synthetic statistics under guard; available canonical real-data databases contain only `gradation`, so no real-data render claimed |
| `artifacts/ehk_iw_threshold_20261128/complete512_comparison.pdf` | `validation.pathway_metrics.report export` | Explicit completed report SQLite and report ID | Guarded real-data export of completed 512-task report; emitted basename `comparison.pdf` |
| `fig/f_p_active_step.pdf` | `main_scan.plot` | Same `gradation` statistics | Guarded real-data render with main scan |
| `fig/f_p_h_index_trajectory.jpg` | `main_scan.plot_trajectories` | Same saved adaptive `gradation` trajectories | Guarded real-data render on 24,566 data2/data3 runs; JPG/PDF/PNG and caption generated |
| `fig/f_grad_index_interpret_raw.pdf` | `mechanisms.network_structure.plot_raw` | Same `gradation` statistics and declared cutoff | Guarded real-data render on 24,566 data2/data3 runs |
| `fig/f_replicate_zignani.pdf` | `mechanisms.network_structure.closure_comparison` | Canonical `replicate` statistics | Full CLI rendered synthetic statistics under guard; no canonical real `replicate` dataset available in this audit |
| `artifacts/ehk_recommender_variants_20261120/figures/core_e45_kh0_summary.pdf` | `sensitivity.recommender_variants.variants_review compose` | External schema-1 plot input and matching layout | Guarded real-data render; old 496-task bundle also regenerated with exact saved observations and contrast values |
| `artifacts/ehk_recommender_variants_20261120/figures/core_e45_kh0_cells.pdf` | Same variants module | Same external schema-1 input/layout | Guarded real-data render of all five historical contrasts |
| `artifacts/ehk_staged_interventions_20261119/figures/staged_policy_effects.pdf` | `interventions.staged_switching.manuscript compose` | External staged plot input and layout | Guarded real-data render; old 496-task bundle regenerated with exactly equal panel observations and coverage |
| `artifacts/ehk_staged_interventions_20261119/figures/staged_bridge_effects.pdf` | Same staged module | Same external staged input/layout | Guarded real-data render |
| `artifacts/ehk_staged_interventions_20261119/figures/staged_intervention_cases.pdf` | Same staged module | Same external staged input/layout | Guarded real-data render |
| Proposed `f_simulator_version_comparison.pdf` | `validation.simulator_audit.figures.paper_comparison` | Explicit `--dataset` completed audit and `--case-review` certified endpoint opinions | Guarded real-data render: 768 March/current pairs, 96 cells, 8 seed blocks |

Figure 2's original HTML sources remain editable in `mechanisms/pathway_formation/illustrations/`. Their network generator used unrecorded `Math.random()` values and CDN exports. The native renderer needs neither browser nor network and records its explicit deterministic seed. It regenerates the five illustrative states; it does not claim recovery of the historical unrecorded random graphs or supply simulation evidence.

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
