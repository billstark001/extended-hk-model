# EHK entry-point migration

The scientific owner directories replace the old import/CLI paths. This table is documentation, not an alias registry. Frozen task names, data profiles (`staged`, `staged_timing`, `recommender_variants`) and saved statistics modes retain their recorded meanings. [Reproduction](paper-reproduction.md) explains new-run identities and archive relocation.

| Former entry / package | Current owner or entry |
|---|---|
| `experiments.paper.run gradation` | `experiments.paper.run main_scan` |
| `experiments.paper.run epsilon` | `experiments.paper.run confidence_boundary` |
| `experiments.paper.run mech` | `experiments.paper.run pathway_cases` |
| `experiments.paper.run replicate` | `experiments.paper.run closure_comparison` |
| `experiments.paper.analysis.run` | `experiments.paper.analyze` (statistics modes `gradation/epsilon/replicate` remain) |
| `experiments.paper.scenarios` | `experiments.paper.protocols` registry; purpose-owned design modules supply tasks |
| `experiments.paper.study` | `ehk.micro.original` |
| `experiments.paper.pathway_index.plot_trajectories` | `experiments.paper.main_scan.plot_trajectories` |
| Other `experiments.paper.pathway_index` figures / summaries | `experiments.paper.mechanisms.network_structure` |
| `experiments.paper.replicate.plot` | `experiments.paper.mechanisms.network_structure.closure_comparison` |
| `experiments.paper.pathway_controls` | `experiments.paper.mechanisms.pathway_formation` |
| `experiments.paper.mechanism_cases.figure1_design` / `plot_baseline` | `experiments.paper.mechanisms.pathway_formation.figure1_design` / `plot_baseline` |
| `experiments.drift_probe` | `experiments.paper.mechanisms.force_landscape` |
| `experiments.paper.mechanism_cases.plot_supplement` | `experiments.paper.mechanisms.force_landscape.plot_supplement` |
| `experiments.paper.bridge_dynamics` | `experiments.paper.reposting.natural_evolution` |
| `experiments.paper.mechanism_cases.plot_cluster_and_repost[_revised]` | `experiments.paper.reposting.natural_evolution.plot_cluster_and_repost[_revised]` |
| `experiments.paper.recommendation` | `experiments.paper.interventions.staged_switching` |
| Timing design/analysis previously in `recommendation` | `experiments.paper.interventions.timing` (saved profile `staged_timing`) |
| `experiments.paper.epsilon_scan` | `experiments.paper.sensitivity.confidence_boundary` |
| `experiments.paper.recommender_variants` | `experiments.paper.sensitivity.recommender_variants` |
| `experiments.paper.pathway_metrics.figure5` | `experiments.paper.mechanisms.network_structure.cutoff_audit` |
| Other `experiments.paper.pathway_metrics` | `experiments.paper.validation.pathway_metrics` |
| `experiments.paper.metric_comparison` | `experiments.paper.validation.pathway_metrics.alignment` |
| `experiments.paper.kde_approximation` | `experiments.paper.validation.numerical_measurement` |
| `recommendation_shared.runtime` under `experiments.paper` | `ehk.micro.paired` |
| `recommendation_shared.storage` / `analysis` / `analysis_types` | `ehk.analysis.storage` / `arms` / `arm_types` |
| `recommendation_shared.plot` | `ehk.plotting.effects` |
| `recommendation_shared.bundle` CLI | `tools.paper_records.bundle` |
| `recommendation_shared.bundle` library | `ehk.analysis.bundle` (explicit reader/analyzer callbacks; no CLI or experiment registry) |
| `recommendation_shared.import_json` / `migrate_jobs` CLI | `tools.paper_records.import_json` / `tools.paper_records.migrate_jobs` |
| `experiments.paper.pathway_index.data_utils` | `ehk.analysis.trajectories` |

The full module prefix on the last eight old entries is `experiments.paper.`. Shared source, storage and measurement-location services belong to `src/ehk` or `src/common`; they do not import experiment designs. The root `experiments.paper.run` dispatches canonical scientific profiles. It does not retain the old `gradation/epsilon/mech/replicate` simulation choices.

Historical artifacts preserve their original commands, hashes and source maps as evidence. They are not instructions to use removed modules. Current live guides and paper-side calls use the new paths. Existing raw readers and authentication remain; moving code is not permission to rewrite frozen observations or attach a corrected tie-rule claim to old data.

Study output settings now follow the scientific owner. Replace old settings in local environment files explicitly; there are no fallback environment aliases. `--output` continues to select a destination directly.

| Output owner | Current setting |
|---|---|
| Main scan | `EHK_MAIN_SCAN_OUTPUT_DIR` |
| Confidence boundary | `EHK_CONFIDENCE_BOUNDARY_OUTPUT_DIR` |
| Network structure and closure | `EHK_NETWORK_STRUCTURE_OUTPUT_DIR` |
| Pathway formation and Figure 1 | `EHK_PATHWAY_FORMATION_OUTPUT_DIR` |
| Natural reposting and Figure 4 | `EHK_REPOSTING_OUTPUT_DIR` |
| Force landscape renderer | `EHK_FORCE_LANDSCAPE_OUTPUT_DIR` |

The probe's explicit `EHK_SOCIAL_FORCE_INPUT_DIR` and `EHK_SOCIAL_FORCE_OUTPUT_DIR` retain their separate input/record meanings. Statistics input settings such as `SIMULATION_STAT_DIR` and `EHK_STATS_DATABASES` remain input selectors, independent of figure destinations.
