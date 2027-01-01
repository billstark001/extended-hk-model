# Composable theory experiments

A profile selects scientific topics, such as `recommendation`, `matched`, `population`, or the `main` collection. A batch directory owns a frozen execution selection and its results. Its date or purpose has no special role in the design or analysis.

## Select parts and parameters

The independent parts are:

| Part | Computation |
| --- | --- |
| `measure` | Mesoscopic scans from the declared continuum initial law |
| `micro` | Microscopic trajectories, with no mesoscopic prediction run |
| `pair` | Mesoscopic predictions from the complete microscopic initial opinion/graph state, with no microscopic trajectory run |

By default a new topic runs all its available parts. `--part` can be repeated. To run all mesoscopic experiments with one kernel, select both `measure` and `pair`:

```powershell
python -m experiments.paper_theory plan --profile main --part measure --part pair --set 'opinion_method="measure_moving"' --work-dir MESO_WORK
python -m experiments.paper_theory run --profile main --part measure --part pair --set 'opinion_method="measure_moving"' --work-dir MESO_WORK --publish-dir MESO_EXPORT --phase run
```

The selection used for `plan` and `run` must agree. Use distinct directories for different selections. `resume` reads the original selection, plan, and bound executables; changing them requires a new run.

`--set NAME=JSON` replaces a `Parameters` field. Solver fields, B and quadrature apply to mesoscopic parts; microscopic trajectories retain their original observation projection. Physical parameters and recording intervals apply to every selected part. Microscopic/pair population evolution currently requires unit `dt`; independent `measure` numerical controls may use other steps. Changing B does not establish compatibility with an old microscopic observation grid.

`--where NAME=JSON` filters the resulting coordinates. Repeat a name to select several allowed values. Filters also accept `initial`, `branch`, `initial_seed`, `process_seed`, and `selection`. Filtering selects existing coordinates; replacement can introduce a new coordinate. For example, split a topic by update rule, use a chosen moving representation, and disable adaptive stopping:

```powershell
python -m experiments.paper_theory plan --profile recommendation --part measure --where 'dynamics="deffuant"' --where epsilon=0.2 --where ratio=2 --where ratio=4 --set 'opinion_method="measure_moving"' --set 'moving_representation_version="moving_moment_hull_v1"' --request stopping=null --work-dir DD_WORK
```

Use the public representation identifiers accepted by `Parameters`; invalid parameter or request names fail during planning. `--request NAME=JSON` replaces recording, stopping or resource options, including `snapshot_taus`. Process branches sharing an initial state schedule one deterministic `pair` task. Task identities depend on their execution specification, not their batch directory or topic membership.

## Execute a subset of a frozen plan

The independent [matched relaxation experiment](../experiments/paper_theory/README.md#matched-relaxation-and-rewiring-eligibility) supplies the revised Figure 4 and S5 from 128 microscopic paths, 32 deterministic baselines and 32 short eligibility controls. Its `micro` and `pair` parts share the complete empirical start. The layouts `matched_relaxation` and `rewiring_eligibility` use dedicated tables because the actual endpoints may differ. The earlier `matched` profile lacks the list and budget records. Both five-topic plans keep their original membership. For the new profile, `--task-where` also accepts `eligibility` with values `observed`, `finite`, `edge_stock` and `receiver`.

For the pure microscopic population experiment, `--profile population_micro` defines the complete Random/Opinion4/Structure4 by N=250/500/1000/2000/4000 grid. It has only the `micro` part, uses EHK natural stopping and caps physical time at 20,000 rounds (tau=400 at alpha=.02). The default includes three confidence radii and both update rules, giving 1,440 trajectories with four initial states and four processes per state. `--where epsilon=0.4` selects 480. This new profile does not change the original paired `population` profile or a saved manuscript plan. See the [population commands](../experiments/paper_theory/README.md#pure-microscopic-population-experiment).

`--task-where NAME=JSON` limits this invocation to existing frozen tasks. It uses the same coordinate names as `--where`, plus `kind` and `id`; repeated values of one coordinate form a union, and different coordinates intersect. `--task-ids-file PATH` reads a nonempty JSON array of unique task IDs and intersects it with any coordinate filters. Unknown IDs and an empty resulting scope fail. These operational options preserve the complete original plan, scientific selection, task identities, producer bindings and cache validation. They can change between invocations without changing the scientific experiment.

```powershell
python -m experiments.paper_theory resume --run-dir ORIGINAL_WORK --publish-dir ORIGINAL_EXPORT --phase run --task-where epsilon=0.4
python -m experiments.paper_theory resume --run-dir ORIGINAL_WORK --publish-dir ORIGINAL_EXPORT --phase run --task-ids-file selected-task-ids.json
```

Subset execution requires `--phase run`. It validates and skips completed selected tasks through the owning run's original cache, and schedules only the remaining selected tasks. Each attempt writes `task_scope.json` in its local control directory, recording the original plan fingerprint, full plan count and every selected ID. Completing this invocation means the selected scope completed; the full plan may remain incomplete. `status` continues to report the complete frozen plan.

Export the same scope to a separate portable source before composing it with other experiments:

```powershell
python -m experiments.paper_theory export --run-dir ORIGINAL_WORK --output-dir SELECTED_SOURCE --task-where epsilon=0.4
python -m experiments.paper_theory analyze --source measure=SELECTED_SOURCE --source measure=OTHER_WORK --output-dir COMBINED
```

The derived source uses its own `experiment.sqlite` for selected observations and retains the selected tasks and authenticated original plan, with original producer identities and raw hashes. Selected tasks without records remain missing in its coverage; unselected tasks do not enter the combined analysis. Repeating the same export refreshes its records. Changing the selected task set requires a new destination. `export` launches no solver and does not modify the original data. This is explicit reuse at the scientific data IO boundary; it does not copy another run's raw files into a new run's cache.

`--request max_request_working_set_bytes=1073741824` explicitly permits a 1 GiB estimated working set per mesoscopic request. The option accepts a positive integer byte count; omission retains the Go solver's default limit. Current B321 moving HK controls exceed the default 512 MiB estimate, so select a larger budget when the machine has sufficient memory for the requested concurrency. This resource option remains in authenticated task/cache specifications but does not distinguish scientific pairing coordinates or change the numerical equations.

## Compose offline analysis inputs

Repeated `--source [PART=]PATH` arguments select records from raw datasets, portable SQLite experiment directories or authenticated historical CSV exports. A bare path selects all parts. No source is preferred because it is newer or belongs to a named campaign:

```powershell
python -m experiments.paper_theory analyze --source measure=MESO_EXPORT --source micro=OLD_EXPORT --output-dir COMBINED
python -m experiments.paper_theory plot --run-dir COMBINED --output-dir FIGURES
```

Independent continuum scans and microscopic paths remain distinct evidence. To replace historical paired predictions, explicitly select `pair=NEW_PAIR_EXPORT` (or a verified pair-overlay directory). An explicit pair selection suppresses historical embedded predictions; missing matches are reported instead of filled with old predictions. Pairing checks complete initial-state hashes, physical and initialization parameters, and observation clocks. Different recorded grids may join for energy and terminal-peak comparisons; their original grids remain explicit, and CDF/field comparisons require compatible grids. Multiple representations remain distinct comparison groups.

`micro=PATH` selects only microscopic observations, including when an old record also embeds a prediction. Use a bare path or `all=PATH` to retain both halves of an old combined record. Select each desired prediction explicitly when combining old microscopic evidence with new solvers.

The output contains one `experiment.sqlite` holding portable observation documents, lossless compressed arrays, derived tables and analysis cache blocks, plus the small frozen-plan, composition, report and manifest files. Logical table names such as `mean_release`, `matched_curves_by_peaks`, `matched_energy_gaps_by_peaks`, `conditional_energy_gaps` and `numerics` identify database tables rather than CSV filenames. The original source/producer identities and selected composition remain explicit. Identical copied records are deduplicated; conflicting records fail. The composition can be moved and analyzed without the source directories. Fresh simulation runs continue to reject undeclared historical inputs; reuse occurs in the explicit offline analysis step.

Each independently exported batch or composed analysis directory owns its database; individual trajectories and physical configurations do not each create a database or a directory of derived files. The default pipeline does not create per-record CSV files or per-configuration filesystem caches. Content hashes identify individual documents and table chunks, so adding another batch can reuse unchanged analysis blocks without relying on a whole-database file hash. Finished databases are checkpointed for portable copying. Plotting reads the local database and validated metadata, with no need to reconnect raw source storage.

Authenticated older CSV bundles remain scientific inputs, and small explicit CSV exports from selected figure layouts remain available through shared CSV utilities. The independent `network_snapshot` checkpoint/CSV route and the single-slot energy-fit CSV products retain their own documented contracts.

Combined sources must agree on bootstrap, confidence-interval and plateau definitions. Observation windows and confidence radii remain attached to their own tasks. Numerical-control sources with conflicting reference baselines require separate analyses; no batch is automatically chosen as the reference.

Selected/composed plots render the available energy curves without requiring a full manuscript grid. Original frozen manuscript datasets retain their publication layouts and scientific IO readers. The historical manuscript profile is an immutable source blueprint, not a privileged data batch.

All selected measure tasks share native-support summaries, energy tables and sampled compression diagnostics. When a fixed-grid reference is present at the same declared coordinates, each moving representation receives its own comparison row. Missing final fields remain `not_recorded`; they do not become inferred native states.

## Current publication layouts

The `scaling` topic uses moving B241 and six alpha values through .08 for Figure 2. The `recommendation` topic uses moving B241 at alpha=.02 and retains its original r scan for Figure 3. Marker shape records terminal peak count: one peak is a circle, two a square, and three or more a triangle; hollow/filled status independently records terminal-platform confirmation. The retained `matched` layout uses B241 for the earlier Figure 4. Its renderer can combine fixed and moving predictions supplied through ordinary part/source selection, without defining a separate comparison campaign.

The numerical topic includes B81/161/241/321, with Q33/dt1 and the explicitly declared B241 reference. Figure S3 retains all three confidence radii in columns, with Structure4 above Opinion4. Each panel combines comparisons with the same and different recorded terminal peak counts and displays normalized full-energy L1 gaps. Same-peak comparisons use a magnitude gradient; different-peak comparisons use a fixed purple color while retaining their numerical values. Its five control rows are B81/B161/B321, Q9 and dt0.5; the reference self-comparison remains in the analysis table but is hidden in the figure. Axis labels retain the compact abbreviations, expanded in the caption. Unknown peak counts remain explicitly identified. The figure uses the shared publication font and point sizes.

The formal discrepancy is `D = integral_0^T |U-U_ref| d(tau) / (T U_ref(0))`, with no terminal-plateau subtraction. Analysis and exported bounds store fractions; percentage axes multiply them by 100 only when rendering. The default `pair_max_last_value` policy sets T to the later recorded endpoint and holds the shorter curve at its last value. This approximation does not turn the held interval into observed data: both endpoints, held durations, coverage and normalization statuses remain in the tables and plot metadata. Nonpositive reference initial energy gives an undefined normalized gap rather than an epsilon-adjusted denominator.

```powershell
python -m experiments.paper_theory plot --run-dir ANALYSIS --figure scaling --output-dir FIGURES
python -m experiments.paper_theory plot --run-dir ANALYSIS --figure recommendation --output-dir FIGURES
python -m experiments.paper_theory plot --run-dir ANALYSIS --figure matched --output-dir FIGURES
python -m experiments.paper_theory plot --run-dir ANALYSIS --figure response_factors --output-dir RESPONSE_FIGURES
python -m experiments.paper_theory plot --run-dir ANALYSIS --figure numerical_controls --output-dir FIGURES
python -m experiments.paper_theory plot --run-dir ANALYSIS --figure recommendation --plot-set 'opinion_method="measure"' --plot-set bins=241 --output-dir FIXED_FIGURES
# Optional scaling/numerical diagnostic: raw L1 area, without normalization or percent conversion.
python -m experiments.paper_theory plot --run-dir ANALYSIS --figure scaling --comparison-metric integrated_absolute_gap --output-dir RAW_GAP_FIGURES
# Optional strict observed window; both curves must cover T.
python -m experiments.paper_theory plot --run-dir ANALYSIS --figure numerical_controls --comparison-window-policy common_observed --comparison-horizon 120 --output-dir OBSERVED_WINDOW_FIGURES
```

`--figure` can be repeated; `--plot-set NAME=JSON` selects an existing physical or solver cohort without changing the frozen plan or running a solver. Default selected/composed plots retain general energy panels and add the main publication layouts supported by their tables. The optional `response_factors` supplement requires explicit selection and a cohort containing both Random and Opinion4. Legacy frozen publication layouts remain readable.

Figure 2 applies the formal normalized L1 discrepancy to the same recommendation law and relative rate shown in its energy panels. Figure 1(d), Figure 3 and their release-time supplements retain their existing energy-history and release-clock definitions. The `response_factors` supplement keeps the Opinion4/Random release-area contrasts in panels a,b; panels c,d instead compare predictions with the all-process conditional microscopic mean using the normalized L1 statistic in `conditional_energy_gaps`. Their thin intervals bootstrap complete mean curves; the dark ranges span selected configuration point estimates and are not confidence intervals.

Terminal peaks use one physical Gaussian bandwidth (.015), a common display grid (.001), separation (.03), and relative prominence (.02 with .01/.05 sensitivity). Native moving supports and recorded continuous microscopic opinions use their actual atomic law. Fixed cells and older microscopic histograms use the declared piecewise-uniform cell law convolved analytically with the Gaussian kernel, avoiding artificial cell-center combs. Tables retain the peak basis, original grid and sensitivity. New microscopic records preserve the final continuous opinion vector. These are observed distribution peaks, separate from a finite-account consensus certificate.

The scientific schema omits the default fixed `opinion_method=measure` from sparse records. A union table can therefore represent that omission as null, or as an empty CSV cell. Method selection and identity interpret all three representations as the declared fixed default; exported matched comparison CSVs write `measure` explicitly.

The retained `matched` Figure 4 uses every microscopic process within each complete initial state, without splitting by terminal peak agreement. `matched_curves` supplies the two raw-energy rows, with microscopic means and pointwise bands across the HK/initial0, HK/initial1, Deffuant/initial0 and Deffuant/initial1 columns. Both deterministic predictions overlay those same means. The bottom node and edge panels use own-endpoint `conditional_means` release areas, showing the microscopic estimate and conditional bootstrap interval once alongside fixed and moving deterministic areas. These are scaled-time observables, without a percentage conversion or an energy-gap reinterpretation. The bottom legend distinguishes fixed and moving predictions. Complete physical, producer and initial-state/process identities and the microscopic curves/intervals must agree before sharing a microscopic reference. Terminal-peak tables remain separate diagnostics of recorded endpoints; they do not select the formal figure's ensemble. The `response_factors` error panels use the separate normalized-L1 statistic from `conditional_energy_gaps`. Cross-grid evidence retains energy and recorded terminal-peak comparisons without inventing a common CDF or reprojecting the old microscopic observations.
