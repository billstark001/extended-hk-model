# EHK reproduction and data selection

The [experiment catalog](../experiments/paper/README.md) groups implemented work into six scientific themes. This guide distinguishes generating new simulations, measuring saved runs, and rendering authenticated results. Proposed receiver-continuity and production/display experiments remain [planned](paper-planned-experiments.md).

The [macOS execution handoff](paper-macos-execution.md) separates safe setup/checks from the formal supplementary experiments, three-version comparison and numerical audit.

## Install and bind the runtime

Use the [runtime/dependency guide](runtime-dependencies.md) to install this repository and the sibling SMP bindings. Figure 1 requires NetworkX >=3.5 and Python >=3.11 for its explicit `spring_layout(method="force")` protocol; the verified project environment uses NetworkX 3.5. There is no older-version layout fallback. The simulator, recommendation algorithms, RNG, posts and updates belong to `social-media-models`. Build the corrected `smp` and, where required, `smp-probe`; select actual executable paths with `--smp-binary` / `SMP_BINARY_PATH` and `SMP_PROBE_BINARY`. Changing a Python plan does not update a stale executable.

New plans record `ranked_tie_rule="uniform-per-query-without-replacement-v1"`. Corrected Opinion/Structure exact-score ties are sampled uniformly without replacement per query; old plans without the field retain unrecorded provenance. Do not resume corrected dynamics from an old Structure cache. Regenerate reference trajectories and checkpoints from the intended common initialization in a new dataset. Existing raw histories remain valid historical observations of their generating build.

## Shared infrastructure

The model repository contains source designs and workflows, not generated scientific datasets. Use external run, database and figure locations. Existing paper artifacts and portable bundles are optional reuse inputs; the manuscript repository is never required to generate fresh observations. The [history/reposting workflow](../experiments/paper/reposting/history/README.md) provides an explicit `prepare -> run -> analyze -> plot` route from an empty data directory, separately from its optional authenticated pilot adoption.

Execution uses `--concurrency N` throughout, with any positive integer and no repository-imposed upper bound. See the [concurrency guide](concurrency.md) for scheduling, native thread settings and frozen timing records.

The model owns the former paper adapters: validated native measurement is in `ehk.micro.measurement`, and historical fixed-subset certification, paired windows and episode audits are in [`reposting/natural_evolution/fixed_subset`](../experiments/paper/reposting/natural_evolution/fixed_subset/README.md). All scientific input locations are explicit; the manuscript checkout is optional. The workflows use `common.io`, `common.storage.tables`, `common.plotting.files` and `common.runtime.locks` directly. Native probe builds and immutable receipts belong to `ehk.micro.bridge_collection`; `ehk.micro.probe.runtime` adds process-owned, serialized interactive clients and a bounded defaults cache. Batch tasks keep independent clients. Set `SMP_PROBE_BINARY` explicitly, or select a source using `SMP_SOURCE_DIR`. Interactive source builds cache under `outputs/runtime/probe` (override with `SMP_PROBE_CACHE`). Call `runtime.clear()` while idle after editing native sources. Existing probe receipt schemas/build flags and native archive versions are retained; changed inputs require a new study binding. Diagnostic archive reads import `ehk.micro.native_archive.load_native_archive` directly.

## Generate new seeded original-design runs

```sh
python -m experiments.paper.run main_scan --plan-only
python -m experiments.paper.run confidence_boundary --plan-only
python -m experiments.paper.run closure_comparison --plan-only
python -m experiments.paper.run pathway_cases --plan-only
python -m experiments.paper.run confidence_boundary_kh0_local --plan-only
python -m experiments.paper.run closure_comparison_kh0 --plan-only

python -m experiments.paper.run confidence_boundary --run-dir /path/to/new/epsilon --smp-binary /path/to/smp --freeze-only
python -m experiments.paper.run confidence_boundary --run-dir /path/to/new/epsilon --smp-binary /path/to/smp --concurrency 4
```

`--workspace` selects an explicitly configured `sim_ws.json` entry and is mutually exclusive with `--run-dir`. Freeze the final code/executable before production. The plan, actual source/binary binding and journal live under the run's `.paper-runtime`; each SMP directory retains its resolved metadata. Different frozen plans, root seeds, executables or bound code require a fresh output directory. No old unseeded run is assigned a new seed retrospectively.

The canonical simulation profiles are `main_scan`, `confidence_boundary`, `pathway_cases`, `closure_comparison`, and the two explicitly named history-0 checks. Historical persisted task IDs remain unchanged where the protocol preserves them. New epsilon and closure designs prescribe shared initialization seed identities within a repeat across treatments; preserve actual initial-state evidence when certifying executed pairs. The main scan retains its independent historical seed coordinates.

Figure 1 has its own two-example [fixed design](../experiments/paper/mechanisms/pathway_formation/FIGURE1.md). Paired full/q-zero/alpha-zero process controls use [pathway_formation](../experiments/paper/mechanisms/pathway_formation/README.md). Neither is generated by selecting a result after a control branch has evolved.

## Measure saved trajectories

Statistics modes `gradation`, `epsilon` and `replicate` describe saved-data families. These are deliberately distinct from the canonical simulation-profile names.

```sh
python -m experiments.paper.analyze epsilon --raw-root /path/to/new/epsilon --metadata-source record --origin epsilon-seeded --database /path/to/epsilon-stats.sqlite --concurrency 4
python -m experiments.paper.analyze replicate --design closure_comparison_kh0 --raw-root /path/to/new/closure-kh0 --metadata-source record --origin closure-kh0-seeded --database /path/to/closure-kh0-stats.sqlite --concurrency 4
```

New records must use their actual metadata. `--metadata-source original-design` is an explicit declaration for supported historical records missing `metadata.json`; it does not establish a seed, source build or matched initialization. A missing raw input never silently selects another source.

The canonical four-index core is `ehk.metrics`: clustered-reference I_p/I_s, current user-weighted edge-endpoint I_h, chronological signed adaptive I_w with endpoint completion by default, and production Gaussian linear binning at B=4081. `--no-endpoint-complement` defines an explicit analysis variant. New peak analysis defaults to distance 50 and records its Leiden seed; peak-distance 20 is an explicitly selected sensitivity. P/E first-passage order and confidence-component terminal outcomes remain separate diagnostics.

The parent process commits authenticated per-run results to SQLite; formula, numerical protocol and input changes invalidate reuse. Missing and failed tasks remain visible. See [analysis details](paper-analysis.md). Generic database-location selection now lives in `ehk.analysis.locations`; renderer defaults do not identify a scientific cohort.

## Select archives by identity and actual location

Drive letters from older receipts are historical locations. The current F drive is not assumed to be the archived experiment volume. Pass the actual mounted root with `--raw-root`, `--run-root`, `--data-root`, or the explicit per-profile raw-root override of the relevant reader. Select the matching SQLite origin and analysis ID independently of the physical path. Preserve source fingerprints and use only documented relocation validation; never copy another batch into a missing slot.

Existing statistics can be rendered without attaching the original raw volume when the requested reader needs only the authenticated database. Figure 1 recomputes from raw runs; the Figure 4 renderer reads primary statistics plus authenticated bridge-analysis tables. Bridge acquisition still requires the saved raw sources. See [Figure 4](../experiments/paper/reposting/natural_evolution/FIGURE4.md).

## Paired intervention and sensitivity datasets

```sh
python -m experiments.paper.run staged --plan-only
python -m experiments.paper.run staged_timing --plan-only
python -m experiments.paper.run recommender_variants --plan-only
python -m tools.paper_records.bundle export --dataset /path/to/staged --output /path/to/staged-bundle --require-complete
```

The respective scientific owners are [staged switching](../experiments/paper/interventions/staged_switching/README.md), [timing](../experiments/paper/interventions/timing/README.md), and [recommendation sensitivity](../experiments/paper/sensitivity/recommender_variants/README.md). The existing campaign retains profile names and on-disk identities, while Python imports and entry points use the new owner paths. Shared libraries accept callbacks rather than dispatching scientific profiles.

The replacement recommendation-sensitivity protocol uses 14 main arms including uniform Random, plus seven local controls at the central core cell (7,056 trajectories). Each arm runs at most 20,000 updates or to natural stopping. Use the current experiment guide and a new dataset; this experiment does not read its former six/nine-arm protocols. Natural stopping requires an executable that retains the actual terminal observation and final exposure window.

The independent [simulator audit](../experiments/paper/validation/simulator_audit/README.md) prepares a March/pre-fix/current comparison from authenticated common physical initial states, with individual and grouped runtime tables. Its 2,304 long trajectories are not part of recommendation sensitivity. The March reconstruction is committed on `repro/202603-58f8a49-deterministic`; the current terminal-observation repair is on Go `main` at `bc2fc2d`. Bind the actual source and binary hashes when building a new campaign.

Use the [paired-data guide](paired-datasets.md) for SQLite arm commits, physical/RNG checkpoint pairing, import, portable bundles and raw-root mapping. Canonical metric alignment on those histories belongs to [validation/pathway_metrics/alignment](../experiments/paper/validation/pathway_metrics/alignment/README.md). A 16-step exported observation grid does not replace the full adaptive trajectory integral.

## Render and verify

The [manuscript figure inventory](manuscript-figures.md) covers EHK and theory figures, including their supplements and the theory figure reused by technical notes. Lifted remains outside this migration. Rendering uses model code plus explicitly selected raw data, authenticated databases or portable plot bundles. Copying a figure from the manuscript checkout is not a reproduction route.

Use each study's `--help` and guide, with explicit input databases/origins/analysis IDs and a separate output. The [main-scan guide](../experiments/paper/main_scan/README.md) retains authenticated historical selections and history scopes. The [entry-point migration](paper-entrypoint-migration.md) maps old commands to current owners; no old Python aliases are retained.

Rendering or remeasuring old data does not change its generating rule. A source move or scientific protocol change may require a new analysis identity; keep old receipts and raw files rather than rewriting them. This repository reorganization does not run experiments or alter manuscript result values.
