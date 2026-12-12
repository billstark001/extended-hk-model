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

`--request max_request_working_set_bytes=1073741824` explicitly permits a 1 GiB estimated working set per mesoscopic request. The option accepts a positive integer byte count; omission retains the Go solver's default limit. Current B321 moving HK controls exceed the default 512 MiB estimate, so select a larger budget when the machine has sufficient memory for the requested concurrency. This resource option remains in authenticated task/cache specifications but does not distinguish scientific pairing coordinates or change the numerical equations.

## Compose offline analysis inputs

Repeated `--source [PART=]PATH` arguments select records from raw datasets or portable exports. A bare path selects all parts. No source is preferred because it is newer or belongs to a named campaign:

```powershell
python -m experiments.paper_theory analyze --source measure=MESO_EXPORT --source micro=OLD_EXPORT --output-dir COMBINED
python -m experiments.paper_theory plot --run-dir COMBINED --output-dir FIGURES
```

Independent continuum scans and microscopic paths remain distinct evidence. To replace historical paired predictions, explicitly select `pair=NEW_PAIR_EXPORT` (or a verified pair-overlay directory). An explicit pair selection suppresses historical embedded predictions; missing matches are reported instead of filled with old predictions. Pairing checks complete initial-state hashes, physical and initialization parameters, and observation clocks. Different recorded grids may join for energy and terminal-peak comparisons; their original grids remain explicit, and CDF/field comparisons require compatible grids. Multiple representations remain distinct comparison groups.

`micro=PATH` selects only microscopic observations, including when an old record also embeds a prediction. Use a bare path or `all=PATH` to retain both halves of an old combined record. Select each desired prediction explicitly when combining old microscopic evidence with new solvers.

The output contains portable observations, the original source/producer identities, the selected composition and its analysis tables. Identical copied records are deduplicated; conflicting records fail. The composition can be moved and analyzed without the source directories. Fresh simulation runs continue to reject undeclared historical inputs; reuse occurs in the explicit offline analysis step.

Combined sources must agree on bootstrap, confidence-interval and plateau definitions. Observation windows and confidence radii remain attached to their own tasks. Numerical-control sources with conflicting reference baselines require separate analyses; no batch is automatically chosen as the reference.

Selected/composed plots render the available energy curves without requiring a full manuscript grid. Original frozen manuscript datasets retain their publication layouts and scientific IO readers. The historical manuscript profile is an immutable source blueprint, not a privileged data batch.

All selected measure tasks share native-support summaries, energy tables and sampled compression diagnostics. When a fixed-grid reference is present at the same declared coordinates, each moving representation receives its own comparison row. Missing final fields remain `not_recorded`; they do not become inferred native states.

## Current publication layouts

The `scaling` topic uses moving B241 and six alpha values through .08 for Figure 2. The `recommendation` topic uses moving B241 at alpha=.02 and retains its original r scan for Figure 3. Marker shape records terminal peak count: one peak is a circle, two a square, and three or more a triangle; hollow/filled status independently records terminal-platform confirmation. `matched` uses B241 for Figure 4. Its renderer can combine fixed and moving predictions supplied through ordinary part/source selection, without defining a separate comparison campaign.

The numerical topic includes B81/161/241/321, with Q33/dt1 and the explicitly declared B241 reference. Figure S3 retains all three confidence radii in columns, with Structure4 above Opinion4. Each panel separates comparisons with the same and different terminal peak counts and shows only relative residual-area changes. Its five control rows are B81/B161/B321, Q9 and dt0.5; the reference self-comparison remains in the analysis table but is hidden in the figure. Unknown peak counts remain explicitly identified. The figure uses the shared publication font and point sizes.

```powershell
python -m experiments.paper_theory plot --run-dir ANALYSIS --figure scaling --output-dir FIGURES
python -m experiments.paper_theory plot --run-dir ANALYSIS --figure recommendation --output-dir FIGURES
python -m experiments.paper_theory plot --run-dir ANALYSIS --figure matched --output-dir FIGURES
python -m experiments.paper_theory plot --run-dir ANALYSIS --figure numerical_controls --output-dir FIGURES
python -m experiments.paper_theory plot --run-dir ANALYSIS --figure recommendation --plot-set 'opinion_method="measure"' --plot-set bins=241 --output-dir FIXED_FIGURES
```

`--figure` can be repeated; `--plot-set NAME=JSON` selects an existing physical or solver cohort without changing the frozen plan or running a solver. Default selected/composed plots retain general energy panels and add the publication layouts supported by their tables. Legacy frozen publication layouts remain readable.

Terminal peaks use one physical Gaussian bandwidth (.015), a common display grid (.001), separation (.03), and relative prominence (.02 with .01/.05 sensitivity). Native moving supports and recorded continuous microscopic opinions use their actual atomic law. Fixed cells and older microscopic histograms use the declared piecewise-uniform cell law convolved analytically with the Gaussian kernel, avoiding artificial cell-center combs. Tables retain the peak basis, original grid and sensitivity. New microscopic records preserve the final continuous opinion vector. These are observed distribution peaks, separate from a finite-account consensus certificate.

Figure 4 classifies each microscopic process against each deterministic prediction before calculating conditional means and bootstrap intervals. Fixed and moving methods therefore retain their own same-peak and different-peak process subsets, with their sample counts and full initial/producer identities. Missing methods and empty categories remain explicit. Cross-grid evidence retains energy and recorded terminal-peak comparisons without inventing a common CDF or reprojecting the old microscopic observations.
