# Shared EHK paired datasets

The reusable paired-data services support [staged interventions](../experiments/paper/interventions/staged_switching/README.md), [timing](../experiments/paper/interventions/timing/README.md), [implementation sensitivity](../experiments/paper/sensitivity/recommender_variants/README.md) and subsequent studies. They own model-specific execution and record integrity; each scientific study owns its designs, treatment arms, comparisons and scheduling policy.

| Service | Owner |
|---|---|
| Task lifecycle, scheduling, lock, progress, hash and transactional storage primitives | `common.experiments`, `common.runtime`, `common.io`, `common.storage` |
| Native jobs, physical checkpoint/RNG pairing and arm reuse | `ehk.micro.persistent`, `ehk.micro.paired` |
| Authenticated arm/task indexes and actual raw-root mapping | `ehk.analysis.storage` |
| Arm summaries, exposure columns, paired-table helpers | `ehk.analysis.arms`, `ehk.analysis.arm_types` |
| Portable SQLite snapshots and bundle validation with explicit study callbacks | `ehk.analysis.bundle` |
| Generic EHK effect plots | `ehk.plotting.effects` |
| Import, old job conversion and bundle-export CLI | `tools.paper_records`, using owner callbacks from `experiments.paper.study_registry` |

The former `experiments.paper.recommendation_shared` package is removed. Reusable `ehk` services do not import scientific experiment modules. Readers receive a plan validator; bundle services receive a reader/analyzer. The maintenance command obtains explicit owner callbacks from `experiments.paper.study_registry` using the recorded profile. The common nine-cell comparison protocol is scientific design in `experiments.paper.comparison_protocol`, not runtime infrastructure. See the [migration table](paper-entrypoint-migration.md).

## Native observations and arm completion

Scientific raw histories, full recovery checkpoints, frozen designs, task IDs, root seeds and per-arm generating executable identities are preserved. Observations and analysis use `analysis.sqlite`; one parent-process writer owns its connection. Workers submit acknowledged arm/task transactions. Native jobs return structured stdout, not new `observations.json` or task JSON sidecars.

Completed arms commit immediately. Pending task indexes support recovery but are excluded from formal scientific task readers. Final publication atomically commits the formal task index and retires the pending index; incomplete stages cannot count as a complete task or release a timing gate. A finished native checkpoint can reproduce an uncommitted response without advancing the simulation. File-based cancellation supports graceful checkpoints on Windows.

Branches share a prescribed physical checkpoint and full RNG state, verified where the paired runner starts the branch. They need not receive identical future random draws after diverging dynamics. Seed equality or a common repeat label alone does not certify initial-state equality. Complete-cohort requirements and paired contrasts are provided by the scientific study; missing arms remain missing.

Fixed versus natural stopping is an explicit execution option owned by each study. Recommendation sensitivity uses natural stopping with a 20,000-update cap and preserves an off-cadence actual terminal observation, including the remaining exposure window. Other paired studies retain their declared fixed horizons. Task-local arms are required only at their prescribed coordinates; their absence elsewhere is planned scope, not missing data. The replacement recommendation-sensitivity and simulator-audit protocols have no old-result reader; generic historical import does not make their retired schemas accepted.

## Historical JSON import and relocation

```sh
python -m tools.paper_records.import_json --source /path/to/old-dataset-or-bundle --output /path/to/new-observations --raw-root /path/to/actual-raw-dataset
```

Import authenticates frozen task/arm identities, bindings, observation grids, update denominators and bundle hashes. It cross-checks available raw summaries and records original hashes. Missing raw files remain explicitly missing. Normal readers use SQLite and do not fall back to JSON. The import records a raw-root mapping and does not alter the source, assign absent RNG seeds or relabel the generating rule.

An archived F-drive path is historical evidence, not the current mounted volume. Supply the actual root explicitly. On a current local observation copy, raw data may remain on an unmounted archive; offline tasks requiring those files remain unavailable until relocation is authenticated.

## Export portable observations and analysis

```sh
python -m tools.paper_records.bundle export --dataset /path/to/dataset --output /path/to/bundle --require-complete
```

The command validates observations, creates a consistent SQLite backup including committed WAL content, calls the owning study's analysis and exports portable tables/provenance. `--require-complete` requires every task and arm in the recorded protocol; omit it for an explicitly partial export. Export starts no simulation. The observation-database location and actual raw root remain separate identities. CSV is an export, not a fallback database.

Use [metric alignment](../experiments/paper/validation/pathway_metrics/alignment/README.md) to recompute canonical indices on raw branch histories and join them to saved P/E observations. Full I_w requires the complete shared prefix and each branch's adaptive trajectory; it cannot be replaced by the exported 16-step observation grid.

## Corrected ties and immutable producer identity

New EHK plans record `ranked_tie_rule="uniform-per-query-without-replacement-v1"`. This is the scientific identity of the supported rule, not a selectable tuning parameter. Bind the actual corrected `smp` executable before a new study. Keep the intended initialization identity, but create new reference trajectories and checkpoints. Do not continue corrected Structure dynamics from old caches, which lack the required noisy-score state.

A historical plan missing the field has an unrecorded rule. Its recorded bytes, source-map keys, per-arm binary provenance and fingerprints remain unchanged. Moving a Python module does not authorize rewriting historical manifests or describing old runs as corrected. A timing gate from old/unrecorded ties cannot release a corrected timing campaign.

Frozen native jobs using the retired file-output protocol require explicit conversion:

```sh
python -m tools.paper_records.migrate_jobs /path/to/dataset
```

Conversion archives original job bytes and changes output-control metadata only. It does not change the executable, scientific checkpoint, treatment rule or RNG identity. New parameters, arms or executables require a new dataset; there is no automatic old-protocol fallback.
