# Repository architecture

The model is a source-only scientific reproduction repository. Its [reproduction contract](reproduction-contract.md) requires generation from an empty data directory through analysis and plotting, independent of the manuscript checkout. Generated datasets and figures stay external, regardless of size; authored designs, layouts and protocol declarations remain source.

`experiments/` owns study design and orchestration: select cases, freeze plans, call libraries, assemble analyses/tables, and choose/layout plots. Algorithms, system operations, mathematical models and statistical estimators belong in `src/`. Analysis may select/group records and call estimators; an estimator or optimizer must not depend on experiment modules, output paths or historical artifacts.

`src/common` owns model-independent settings, I/O and hashes, numerical/statistical tools, plotting primitives and process/build/environment services. `src/ehk` owns microscopic observables, geometry and model-specific visualizations. Both `experiments/paper` and `experiments/paper_theory` use `common.experiments` for their durable task lifecycle. Scientific observable definitions, statistical choices and figure selection remain study-owned.

`common.plateau` implements configurable initial-plateau diagnostics independently of a study. `ehk.analysis.activity` reads bounded native activity prefixes and authenticated portable NPZ collections; `ehk.analysis.activity_platforms` combines R/V windows and algorithm contrasts. `experiments/paper/main_scan/activity_platform` owns the sixteen-pair design, explicit cohort selection, collection/import workflow, sensitivity settings and external figures. Historical caches retain their original producer identities when adopted.

`ehk.micro.measurement` owns validated interactive group/bridge measurements. Historical cohort certification, paired-window comparisons, episode audits and rendering live in `experiments/paper/reposting/natural_evolution/fixed_subset`; their authenticated inputs are explicit paths. No executable workflow requires the manuscript checkout or imports `paper_api`. `common.runtime.locks.file_lock` supplies process-released ownership for sessions, native build publication and collection-lock probes. Probe receipt construction lives in `ehk.micro.bridge_collection`; `ehk.micro.probe` owns interactive client/defaults caching and `ehk.micro.native_archive` owns diagnostic native archive decoding. These adapters reuse the shared infrastructure rather than another probe builder.

`ehk.bridges` reads public probe SQLite collections and owns exact bridge-window and censored episode statistics; qualification remains in the Go library. `common.survival` provides weighted KM/restricted means independently of a study. The [six-point bridge workflow](../experiments/paper/reposting/natural_evolution/README.md) owns source selection, authenticated collection prefixes, windows, tables and Figure 4 d–f. It uses the shared task lifecycle and imports no paper-artifact implementation. Collection and derived-analysis identities are separate, so revising an estimator or renderer does not require collecting unchanged native data again.

## Observation contracts

Each experiment declares its scientific outputs in its request builder or
the typed adapter for that study. Keep generic solver and measurement
defaults empty. Declare scalar series, snapshot fields, terminal fields,
their clocks and any required diagnostics separately. A list of times does
not authorize a full state copy. A configuration setting such as pathway
endpoint completion does not request the corresponding observable.

* Identify the consumer before adding a field. Examples include an analysis
  table, a reproducibility check, an explicit audit or a stopping rule.
  Keep required solver diagnostics and physical transitions independent of
  optional recording.
* Select work before allocating a matrix, constructing a reference law,
  computing a reduction or invoking a native inspector. An unselected field
  is absent. A selected zero is an observation.
* Reuse a reduction only for the same state, geometry, normalization and
  sampling convention. Keep pre-update, rewired and post-motion states
  distinct. A cache hit must preserve any subsequent random sample.
* Bind the fields and estimator to the run through its specification and
  producer identity. A numerical approximation needs a named resolution,
  an independent reference check and a benchmark on representative inputs.
  Verify the scientific consumer, including any threshold or stopping time.
* Test empty, single-field and combined requests. Check both regular and
  off-grid samples, required terminal records, conserved quantities and
  equality of the retained physical trajectory.

The [measure request example](measure-moving-runtime.md) and
[distance KDE checks](mesoscopic-kde-equivalence.md) describe the current
mesoscopic contracts. Microscopic adaptive indices share a sampling grid
whose refinement depends on all three metrics.

## EHK scientific ownership and shared services

`experiments/paper` uses six themes; a leaf study owns one scientific purpose or a few closely related purposes. Theme directories provide navigation, not duplicated execution frameworks:

```text
experiments/paper/
  run.py, analyze.py                 canonical simulation and measurement CLI
  protocols.py, study_registry.py    task and scientific callback registries
  comparison_protocol.py            shared nine-cell comparison design
  main_scan/                        scan design, heatmaps and trajectories
  mechanisms/
    pathway_formation/              Figure 1 and full/q-zero/alpha-zero controls
    network_structure/              network organization, Figure 5 and closure comparison
    force_landscape/                frozen-state drift probe and supplementary landscapes
  reposting/natural_evolution/       saved-run bridge collection and complete Figure 4
  reposting/history/                 history × reposting, adopted SQLite observations and paper comparison
  interventions/
    staged_switching/               early/middle/late policy comparison
    timing/                         fixed/state-triggered temporary switching
  sensitivity/
    confidence_boundary/            epsilon selection and local history-0 check
    recommender_variants/           implementation and score-noise/steepness comparisons
  validation/
    pathway_metrics/                independent pathway diagnostics; alignment/ for branch metrics
    numerical_measurement/          explicit KDE numerical audit
    simulator_audit/                three-build paired trajectories and runtime audit
```

The receiver-continuity and production/display extensions remain [planned](paper-planned-experiments.md). The three-build runtime audit has an implemented execution protocol under `validation/simulator_audit`; preparation checks establish workflow execution, not long-run scientific results. The [reproduction guide](paper-reproduction.md) and [entry migration](paper-entrypoint-migration.md) describe implemented commands.

| Layer | Responsibilities |
|---|---|
| SMP Go library and bindings | Model stepping, recommendation and RNG, checkpoint/trajectory/event formats, native group/bridge definitions, feed exposure instrumentation |
| `src/common` | Task lifecycle, frozen plans, locks/recovery, progress, process/build/storage services, hashes, transactions, numerical estimators and plotting primitives |
| `src/ehk/micro` | SMP adapter and persistent jobs; `paired` verifies branch checkpoints/RNG and persists native observations; `original` runs original-design profiles; `traces` decodes actual feeds; `bridge_collection` requests native measurements |
| `src/ehk/metrics` and `bridges` | One canonical metric core and measurement protocol; bridge readers, exact windows and censored episodes; no study-specific cohort selection |
| `src/ehk/analysis` | Authenticated raw/statistics readers and locations; arm storage/summaries, trajectory helpers and portable bundle services; callers provide scientific validators/analyzers |
| `src/ehk/plotting` | EHK graph/trajectory/effect plot primitives; no fixed manuscript panel selection |
| `experiments/paper` | Physical parameter grids, treatment arms, trigger/schedule/failure rules, common-cohort requirements, comparisons, inference choices, result tables and figure composition |
| `tools/paper_records` | Explicit maintenance/import/job-conversion commands and the portable bundle CLI; `experiments.paper.study_registry` supplies owning-study callbacks instead of reusable `ehk` libraries dispatching scientific profiles |

`recommendation_shared` has been removed. Its model-specific execution, storage, arm analysis and effects now live in the EHK source packages above. `ehk.analysis.bundle` is a library with explicit callbacks; `python -m tools.paper_records.bundle` is its command. There are no old Python import or CLI aliases. Frozen task names, profile strings, source-map keys and persisted statistic modes are data-format identities and are not relabeled.

The shared nine-cell parameter and initialization contract for staged, timing and variant comparisons lives in `experiments/paper/comparison_protocol.py`: it is shared scientific design, not model-independent infrastructure. `study_registry.py` provides explicit owner callbacks. General mean/interval and survival estimators belong to common; choices of paired arms, matched complete cohorts, thresholds and strata belong to the scientific study. A common repeat number is not evidence of shared initialization. Reusing an actual reference state requires its physical state/RNG and generating-source binding, while reusing an estimator or renderer need not regenerate unchanged native observations.

Historical raw data remain read-only. New corrected-rule dynamics require a new executable binding and a regenerated reference/checkpoint family from the intended initialization. Neither code relocation nor a source-path mapping repairs an old Structure cache. Moving a recorded source path does not authorize rewriting its hash; supported historical readers authenticate the original producer identity explicitly.

`src/lifted` owns finite-population conditional probabilities, all-agent outcome handling, commitment-time bounds and joint increment diagnostics. Its runtime adapters reuse public theory initialization/transport interfaces and the two Go libraries. `experiments/paper_lifted` owns its named validation/calibration/formal designs, data-dependent follow-up plans and CSV-only figures, using the same `common.experiments` lifecycle and `RunStorage`. Lifted-specific estimators do not belong to `theory`. Shared code remains in its actual owning package; no study imports another study's Python implementation. The existing theory Go instrumentation source is explicitly selected by both builds for initialization. The lifted continuation adapter implements instrumentation, not model stepping. See the [commitment study](../experiments/paper_lifted/README.md).

`src/theory` owns parameters, energies, finite exposure probabilities, recommendation/rewiring operators, transport, distribution/trajectory comparisons and release observables. `release/` includes restricted means, T50/other first-crossing quantiles, plateau diagnostics, conditional statistics and empirical survival/mixture fits. T50 remains available as a sensitivity diagnostic. `runtime/` owns public request schemas, JSONL/binary execution, result identity/completion checks and verified micro/pair references. It does not implement a kinetic/PDE solver. Model-independent binary codecs, array conversion/comparison, subprocess cancellation, retry and local storage staging belong in `src/common`.

```text
src/common/types.py          generic record, transport, storage and provenance contracts
src/common/runtime/          resource environment, Go builds, subprocesses, storage staging
src/common/experiments/      registration, frozen plans, coverage, lifecycle, progress and execution
src/ehk/micro/simulation.py  original-paper SMP scenario adapter
src/common/io/               generic codecs, typed arrays, streaming hashes and CSV I/O
src/theory/types.py          physical parameter, task, request and result contracts
src/theory/runtime/          request/result contracts, pair identity and completion validation
src/theory/release/          mathematical clocks, statistical estimators, empirical fits
experiments/paper_theory/
  __main__.py                one command interface
  types.py                   frozen plans, study protocols and run metadata
  study.py, run.py           scientific stages and run provenance/storage policy
  historical.py             frozen historical table assembly without generation
  runtime/                   study build selection and measure/comparison analysis
    engine/                  Go adapter to the two public runtime libraries
  evidence/                  named formal/smoke topic plans, analysis and figures
  micro_validation/          matched micro/pair, conditional ensembles, finite population
  release_clocks/            completed historical release and tail audits
  operator_validation/       measure/Fokker–Planck and numerical comparisons
  kernel_validation/         finite exposure and mixed-increment audits
  scaling/                   compatible small-update comparison assembly
  energy_scan/               offline node/edge fits and single-slot NPZ figures
  manuscript/                historical supplementary evidence tables
```

The Go adapter can remain under `experiments`: it constructs explicit initial states, invokes public solvers and exports inspection/audit results. Model stepping and recommendation factories remain in the two Go libraries. Existing adapter projection and diagnostic instrumentation are retained; new mathematical/statistical estimators go into `src`. No solver is duplicated in the experiments.

`evidence` is the active workflow, with five independently selectable research topics and separate formal/smoke tasks. `main` and `main_smoke` aggregate their respective five topics. See the named-task table in the study guide. One parameter-only plan generates measure and matched micro trajectories, then restricted means, conditional/hierarchical intervals, recommendation contrasts, fixed-r alpha collapse, state comparisons, numerical controls and finite-N robustness figures. Main includes both zeta=1/4 and a common tau=480 matched window with shorter prefixes. Main smoke traverses the same paths with short horizons; it cannot establish a plateau or a paper result. Own endpoint and fixed pair endpoint normalization are explicit alternatives. Numerical diagnostics do not automatically justify extrapolating an infinite mean.

Old suite/scan/clocks CLI routes and the superseded evidence paper/smoke generators are removed. Uncalled historical script modules and their private helpers are removed as well, including the fixed manuscript figure/claim/budget assemblers. Historical readers, T50 estimators and table analyses cited by the supplement remain importable libraries. Scan generators, whole-grid plot menus and historical smoke/minimum/extended grids have been removed. Energy-scan node/edge fits and single-slot figures remain available through offline `fit-slot` / `plot-slot` actions; their archive readers use saved coordinates and protocols without importing scan designs or solvers. Do not extend a historical scan to produce revised-paper evidence when the shared main plan covers it.

The explicitly versioned `manuscript_20261012` design and its smoke companion restore the 1,884-task original theory manuscript generation route from source. The scientific payload retains its original fingerprint, while new execution records bind the actual runtime and identify fresh repetitions. It is separate from the revised `main` design. Selected supplementary renderers accept the actual new outcomes instead of requiring the old sample's observed counts. The source-only recommendation `completed-20261120` design likewise restores the historical nine-arm experiment without embedding its observations or relabeling it as the current sensitivity protocol. See the [fresh-generation map](fresh-reproduction.md).

The only Python `main()` in `paper_theory` is its canonical `__main__.py`. Launch orchestration receives parsed arguments directly; it does not maintain another CLI or translate arguments into command strings. Runtime calls use their owning module/function rather than old function names or forwarding wrappers. Resume requires the original authenticated run manifest and reads its saved plan, including the original topic metadata. CLI selections use canonical named profiles. Offline record readers preserve the original data formats independently of generation entry points.

Theory has one CSV renderer, `evidence/figures.py`. `analyze` exports complete portable observations and derived tables; plot never imports raw readers or computes statistical estimators. Study colors live in `evidence/figure_style.py`; fonts, panel decoration and saving reuse `common.plotting`. The retired migration script is archived with the Cache original-data backup. Existing frozen datasets remain readable. The pruned 1794-task main design requires a new run directory; retained task IDs and scientific parameters are unchanged.

Dependency direction is `ehk → common`, `theory → common`, and `paper_theory → common/theory/public runtimes`. Neither source package imports experiments. Importing analysis creates no outputs and does not load a solver. CLI startup configures caches and subprocess limits explicitly. Builds bind actual source/toolchain/backend/binary hashes; plans and raw protocols reject incompatible resumes. Offline analysis needs frozen records, not a runtime executable.

TypedDict definitions are concentrated in the three owning layers above; consumers import them directly rather than re-exporting aliases or introducing local duplicate schemas. `Parameters` retains its validated dataclass behavior, while `ParametersData` describes its serialized fields. Measure and microscopic tasks are distinguished by their literal `kind`; microscopic seeds and identities are required. Stored branches allow a shared pair reference, and resolved records require the pair trace. Exact microscopic energies remain separate from optional projected/binned fields. Array annotations specify dtype, while existing validators enforce shape, conservation and scientific identity.

Type declarations do not coerce data or add defaults. Dynamic decoding, dataclass serialization and public binding adapters use explicit casts at their boundaries. The public binding retains ownership of the nested kinetic request schema. Generic codecs keep unknown payloads generic, with scientific readers supplying the precise task/result view. Main/main_smoke frozen plans, task IDs, record bytes and offline compatibility are verified independently of static types.

Large inputs stay outside Git; generated builds, raw records, tables and figures stay ignored. Historical paper artifacts are optional provenance/data inputs, never code dependencies. `evidence` does not read them. CAS 2026 remains external empirical motivation; this repository does not recreate a CAS dataset. See the [study guide](../experiments/paper_theory/README.md) and [three-repository installation](runtime-dependencies.md).

The shared lifecycle has one named-task registry, immutable plan/manifest binding, coverage calculation, exclusive session/active locks, stage dispatcher and durable journal. It delegates bounded execution and recovery to `common.runtime`, retaining `common.pipeline.Context` as the in-process observable cache. Study stages supply their designs and analyses; adapters supply scientific validation, completion checks and NPZ, binary/pair, SMP-directory or SQLite persistence. SQLite writes stay in the parent process while workers compute picklable statistics results. Successful writer closure requires a checked checkpoint; portable backups follow the [SQLite storage contract](sqlite-storage.md).

A generic optional batch callback lets each adapter choose native runtime batching. Only `theory.runtime.task_adapters` imports the mesoscopic batch API; only `ehk.micro.simulation` imports SMP simulation APIs. `common.experiments` imports neither runtime. `common.runtime.process.run_isolated` executes an opaque callable in a separate process group so interruption also cancels native descendants. Completion reports expose elapsed time and throughput-based ETA; committed/cache successes, failures and deferred analysis are tracked separately.

Replaced executors, design dispatchers and forwarding modules are deleted. Frozen historical jobs use `theory.runtime.historical` for authenticated read-only access. Their saved scientific protocols and current study protocols retain their own meaning. The [study guide](../experiments/paper_theory/README.md#shared-experiment-lifecycle) documents CLI, storage and native batch behavior. No Python code aliases preserve the removed orchestration APIs; binary formats and supported CLI routes remain the compatibility boundaries.

Original-paper designs live with their scientific owners. `protocols.py` registers canonical profiles and exposes task generation without import-time simulation. Historical metadata dictionaries and ordering retain their saved-data meaning; new epsilon/closure initialization sharing is a distinct frozen seed protocol. Analysis uses the explicit design selection while retaining historical statistics modes.

`experiments/paper/reposting/history` owns the fixed-grid StructureM9/OpinionM9 comparison at three history lengths and four repost probabilities. Its named formal/smoke plans use the common lifecycle, task adapter, progress/ETA and document storage. Authenticated adoption keeps original producer manifests, timings and hashes; it does not relabel exploratory observations as newly simulated or preregistered. The canonical SQLite run/completion transaction stores summaries, typed index/degree arrays and raw references. Offline analysis needs only that database and its frozen plan. The public `ehk.micro.history` transport links SMP for every-update gzip JSONL histories, separately from the native SMP checkpoint format; it contains no recommendation or dynamics implementation. Only this public adapter is used for new missing tasks. The study's analysis exports portable authenticated tables, and its renderer reads mean tables only to produce one five-panel point-line paper figure. See the [history study guide](../experiments/paper/reposting/history/README.md).

`experiments/paper/mechanisms/force_landscape` owns the eleven-case drift probe and supplementary landscape renderer. Its `all` aggregate uses TaskRegistry; execution, frozen plans, completion journals and timing use the common lifecycle. The former `experiments.drift_probe` entry is removed. Saved record schemas, probe options and environment setting names retain their recorded meaning.

Theory analysis uses `common.experiments.artifacts.ArtifactCache` for immutable derived blocks, with scientific dependencies declared by the study. Raw extraction reuses unchanged CSV records. Summary blocks are scoped by physical comparison group; bootstrap curves, representative fields and CDF variation have independent keys. The source-free CSV bundle includes all recorded scalar series/native grids, analysis protocols, coverage and hashes. `--force` bypasses analysis caches. The legacy binary schemas, frozen identities and default CLI orchestration remain unchanged; `--phase` selects computational stages without introducing another executor. Original-paper/drift-probe stage boundaries are not changed here.

Lifted execution additionally supports a dependency-ready stream through the same `TaskAdapter` lifecycle. `common.experiments.scheduling.ReadyTasks` handles ready tasks and worker acknowledgements; the study supplies family/ratio fairness. Scientific task identity and raw bindings remain fixed while execution attempts record concurrency, scheduling, explicit cumulative limit changes and operational source revisions separately. Live progress uses journal increments and metadata cost samples; it does not replace the authenticated scientific export path.

Shared journal indexing, ready-stream execution, stage coverage, receipt archival, wall-limit extension and adapter restoration belong to `common`. Lifted cost models and forecasting belong to `src/lifted/runtime`, using injected metadata readers rather than importing study modules. `experiments/paper_lifted` owns file selection, fairness policy, engine selection and separately frozen adaptive designs. The shared executor releases dependent tasks only after validated cache reuse or a successful commit; deferred persistence does not release children. Stage coverage includes records committed in earlier attempts.

Live progress and ETA use `common.experiments.progress`: successful service-time samples, optional declared cost groups, validated recurring cost patterns and worker-aware remaining-work aggregation. Cache checks and failed/deferred work do not train successful task costs. After warmup, missing groups borrow labelled parent/global priors and unsupported active tails use explicitly labelled heuristics. The domain-facing remaining-work API retains strict unknown semantics for predictors without support. Domain cost predictors, including lifted continuation forecasts, supply estimates to the same aggregation layer. Progress context managers own rate-limited reporting and heartbeat cleanup; study analysis labels phases and work units without implementing another ETA formula. Operational progress changes do not alter frozen bridge collection identities.

The live counter and snapshot `done/total` retain full dataset coverage, including cached or previously completed results listed separately as `reused`. `remaining` counts unfinished tasks, including active services; finished and reused tasks contribute no remaining cost. Thread service timing starts after cache validation, so validation latency cannot inflate successful service samples or active-service ages. Journals retain their scheduler transitions for auditing.
