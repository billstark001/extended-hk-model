# Early activity plateaus and fixed windows

This study measures how long realized rewiring and opinion activity remain near their initial levels, then compares recommendation algorithms on the same observed interval. The design contains eight diagonal and eight index-reversed antidiagonal `(alpha,q)` pairs on `.005,.01,.03,.05,.1,.3,.5,1`, all four repost probabilities `0,.1,.25,.5`, and StructureM9/OpinionM9 with `k_h=0`. The antidiagonal does not have constant `alpha*q`. A fresh batch contains 12 independent repetitions per setting, or 1,536 runs; use different seed namespaces for additional batches.

Use [`analyze`](#plateau-lengths-and-algorithm-multiples) to estimate how long early activity stays near its initial level. Use [`fixed-windows`](#fixed-windows-through-update-128) to compare the same update intervals across settings, including the later `[64,128)` comparison in the paper. Both commands read the same collection and can run independently.

The maintained implementation is independent of the manuscript checkout. `common.plateau` owns the time-series estimator, `ehk.analysis.activity` owns raw readers and authenticated per-run storage, `ehk.analysis.activity_platforms` owns R/V windows and algorithm contrasts, and `ehk.plotting.activity` owns curve primitives. This package owns the design, cohort selection, commands, sensitivity settings and figure composition. See the [architecture](../../../../docs/architecture.md), [runtime setup](../../../../docs/runtime-dependencies.md) and [portable-data policy](../../../../docs/portable-data.md).

## Generate, measure and render

Run from the model repository after installing its Python environment and SMP runtime. Every data/output path below is external. Start with an empty native run directory; the shared simulation workflow freezes the executable binding, scientific plan and independent seeded initializations. The activity profile filters the main-scan design without changing task names or coordinate seeds.

```sh
python -m experiments.paper.run activity_platform \
  --run-dir /data/activity/native/batch1 --seed-namespace activity-repeat-1 \
  --smp-binary /opt/smp --concurrency 8
python -m experiments.paper.main_scan.activity_platform select \
  --run-root batch1=/data/activity/native/batch1 --output /data/activity/selection.csv
python -m experiments.paper.main_scan.activity_platform collect \
  --selection /data/activity/selection.csv --output /data/activity/collection --concurrency 8
python -m experiments.paper.main_scan.activity_platform aggregate \
  --input /data/activity/collection --output /data/activity/tables
python -m experiments.paper.main_scan.activity_platform analyze \
  --input /data/activity/collection --output /data/activity/diagnostics
python -m experiments.paper.main_scan.activity_platform plot \
  --input /data/activity/tables/cell_time.csv --output /data/activity/figures
python -m experiments.paper.main_scan.activity_platform plot \
  --input /data/activity/tables/cell_time.csv --output /data/activity/figures_symlogy \
  --yscale symlog --atlas-only
python -m experiments.paper.main_scan.activity_platform plot-plateaus \
  --input /data/activity/diagnostics --output /data/activity/figures/plateau_map
```

Repeat `select --run-root DATASET=PATH` to pool additional batches. Selection declares every planned identity and does not silently replace missing runs. Collection requires finished source records. Use an explicit selection CSV for a deliberately reduced cohort; its required columns are `dataset,name,alpha,q,p,policy,history,slice,run_path`, with optional `replicate,horizon,epsilon`. Relative run paths resolve against the CSV, independently of cwd. The native simulation command uses the existing shared plan, journal and resume lifecycle; collection resumes only when its plan, source content and producer binding agree. A failed or incomplete collection has no usable completion receipt.

The collector follows the [concurrency policy](../../../../docs/concurrency.md). The CLI defaults to `--concurrency 8` and the Python API to `collect(..., concurrency=1)`. Changing the reader count preserves the collection plan. When upgrading from the previous collector, use a fresh output directory for new measurements because the plan authenticates the collector source.

## Read historical data

Existing `ehk-activity-extended-v1` and `ehk-activity-validated-prefix-collection-v1` collections remain readable directly by `analyze` and `aggregate`. The importer can additionally copy their authenticated NPZ bytes into a self-contained portable collection, preserving frozen producer metadata and inherited quality cutoffs:

```sh
python -m experiments.paper.main_scan.activity_platform adopt \
  --input /archive/activity-platform/validated --output /data/activity/imported --aggregate
python -m experiments.paper.main_scan.activity_platform analyze \
  --input /data/activity/imported --output /data/activity/imported_diagnostics
python -m experiments.paper.main_scan.activity_platform plot \
  --input /data/activity/imported/tables/cell_time.csv --output /data/activity/imported_figures
```

Import and analysis verify manifest membership, completion receipts, cache hashes, identities, array dimensions and observation lengths. Original documents and observations remain unchanged. Frozen absolute references support explicit `EHK_PATH_MAP` relocation; new paths are owner-relative POSIX references or catalog references. Windows sources and outputs on different drives require declared `EHK_CATALOG` mounts, as described in the portable-data guide. Code hashes use model-repository-relative names. Copying a frozen NPZ does not assign the current producer to its original observations.

Raw historical collection can instead select authenticated completed scalar records with repeated `collect --database STATS_SQLITE --origin original-dataN --raw-root ARCHIVE_ROOT`; archives are then resolved as `ARCHIVE_ROOT/dataN/run/NAME`. This mode records unavailable design slots. It does not require the earlier 128-round experiment, its receipts, or manuscript artifacts. The alternate `--selection` route also supports fresh runs before a statistics database is available.

## Measurements and quality handling

`R(t)=B(t)/n` counts completed tie replacements in update `t -> t+1`; an event whose new target is already followed contributes zero. Raw event step 1 corresponds to `R(0)`. Replay checks valid node IDs, individual out-degree preservation and at most one replacement event per agent/update. SQLite is immutable/read-only/query-only, with nonempty WAL files rejected. No index, graph cache or sidecar is written to source archives.

`V(t)=mean_i(abs(x_i(t+1)-x_i(t)))` preserves the source precision: legacy float32 opinions are converted to float64 before differencing; current native trajectories retain their stored float64 values through the public SMP trajectory reader. Both accumulated-state archives and current chunked trajectories/compressed graphs are supported, with loaded-prefix content hashes and precision recorded. Collection checks opinion range and the necessary HK bound `max_i abs(delta x_i) <= alpha*epsilon + 2e-7`. A violating prefix requires an explicit quality cutoff rather than silently entering an aggregate. Each cutoff supplied through `collect/adopt --censors JSON` names `dataset,name,from_update_t,reason,evidence_sha256`; it retains both R and V on `[0,from_update_t)`, preserves original `T` and requested horizon, and records parent hashes and quality evidence. This operation cannot recertify full-run pathway or terminal statistics. The historical validated collection already contains its cutoff at update 1047; importing that collection inherits the cutoff without reconstructing or repairing opinions.

The default observation horizon is `min(4096, next_power_of_two(max(128,16/min(alpha,q))))`, with an explicit `collect --horizon` override. Natural stops and quality cutoffs shorten observations without padding zeros. The NPZ schema stores `completed` as uint16, `V` as float64 and `metadata_json` without pickle; `R` is reconstructed using the recorded node count. These arrays suffice to change the plateau rule or estimate another window without reopening native archives. Per-agent opinion vectors, posts and graph trajectories are not duplicated in this cache.

`manifest.csv` binds each run to its cache SHA, source identity and observed support; `selection.csv`, `unavailable_slots.csv`, `collection_plan.json` and `collection_complete.json` retain cohort and completion provenance. Aggregation produces `cell_time.csv` with equal-run means, sample SD, 95% Student t intervals and per-step support, plus `coverage.csv` and an authenticated receipt. Actual zero measurements remain in every calculation. The primary tables contain R,V; `aggregate --legacy-coefficients` or `adopt --include-rescaled --aggregate` optionally retains old `h_inferred=R/q,m_inferred=V/alpha` columns. They are rescalings of the same observations.

## Plateau lengths and algorithm multiples

The reference descriptive rule starts at round 0, uses nonoverlapping eight-round block means, and compares them with the first block's value. Two consecutive blocks below 80% or above 120% confirm departure; the candidate plateau ends at the first crossing block. Its span must reach 16 rounds. Isolated excursions remain visible as quality flags; more than 25% out-of-band blocks marks an irregular window. A zero baseline, a short span, insufficient resolution and right censoring have distinct statuses. An unconfirmed trailing crossing is excluded from the retained lower-bound span.

Mean-curve diagnostics use only the prefix supported by every member of the initial cohort. They stop before a natural or quality-related loss of support. For algorithm comparisons, `W` is the intersection of R and V candidates for both algorithms; quality is recomputed within W so a later excursion cannot veto an earlier shared interval. Run means over W give R,V algorithm ratios and `F=(mean_R_Opinion/mean_V_Opinion)/(mean_R_Structure/mean_V_Structure)`. Bootstrap intervals use 2,000 independent within-algorithm run resamples, retaining each run's joint R,V values. They condition on the selected W. Common spans shorter than 16 rounds remain unresolved, with no factor estimate.

Defaults also evaluate 10%/30% tolerance and starts at rounds 4/8. CLI options `--tolerances`, `--burnins`, `--block-width`, `--persistence`, `--minimum-span`, `--irregular-fraction`, `--bootstrap` and `--seed` change these choices and are recorded in the analysis receipt. Secondary single-run checks adapt R block widths to 100/200 baseline events to distinguish low-count noise from unresolvable duration; V uses the configured fixed blocks. Use `--skip-single-runs` to omit that secondary output. `--legacy-coefficients` adds h/m compatibility columns to analysis; they are absent by default. Nonempty analysis destinations require explicit `--overwrite`.

The principal outputs are `mean_platform_diagnostics.csv` and `mean_plateau_reference.csv` (separate R/V lengths and statuses), `policy_joint_platforms.csv` (one algorithm's joint R/V interval), `common_platform_windows.csv` (both algorithms' common W), `platform_coefficients.csv` (R,V means), `platform_algorithm_contrasts.csv` (R,V ratios and F), `reference_platform_coefficients.csv` (wide reference summary), and optional single-run tables. The legacy `mean_plateau_reference20.csv` name is also exported when the 20%/round-0 setting is requested. The analysis receipt binds rule, inputs, executing source and every generated table.

## Fixed windows through update 128

Run these commands on the completed collection from `collect`, an imported collection or the original validated prefix cache. For a new collection dedicated to this comparison, `collect --horizon 128` suffices. Existing longer prefixes can be reused directly. Use separate empty analysis and figure directories.

```sh
python -m experiments.paper.main_scan.activity_platform fixed-windows \
  --input /data/activity/collection --output /data/activity/windows
python -m experiments.paper.main_scan.activity_platform plot-windows \
  --input /data/activity/windows --output /data/activity/window-figures
```

The intervals are `[0,1)`, `[0,16)`, `[16,64)`, `[64,128)` and `[0,128)`. Each starts at the update from step `start` to `start+1`. A run contributes to each interval it fully covers. A prefix ending at step 64 supplies the first three intervals. Missing tails stay missing and observed zero activity counts. Check coverage before comparing windows because the contributing runs can change.

| Output | How to read it |
|---|---|
| `run_windows.csv` | One row per run and window. `short_record` leaves all four estimates empty. `observed` counts available updates up to 128. |
| `cell_windows.csv` | Equal-run means of R, V, `h_inferred=R/q` and `m_inferred=V/alpha`, with sample SD, 95% Student t intervals and support by algorithm. The rescaled R can exceed one. |
| `algorithm_contrasts.csv` | `opinion_over_structure` compares the two algorithm means for each metric. The row `ratio_of_mean_R_over_mean_V` gives F, the ratio of the two R/V ratios formed from these means. |
| `summary.json` | Window coverage, first-update estimates and ratios overall and by slice, and all four repost probabilities for the available `alpha=q=.05` runs. The pooled first-update factor uses per-run R/q and V/alpha before averaging across rates. |
| `fixed_windows_receipt.json` | Input and source identities, window definitions, bootstrap settings and hashes of the four outputs. |

To locate the reported late opinion activity ratio, filter `algorithm_contrasts.csv` to `alpha=q=.05`, `p=0`, `start=64`, `stop=128` and `metric=V`. The original three batches gave approximately 1.17 for this ratio and 0.88 for F on the same interval. All 36 runs per algorithm in this cell covered the window. Across the whole historical design, 4,278 of 4,607 runs reached update 128. The early value of F near 2.37 came from the separately estimated plateau `[0,40)`. A fresh simulation will have its own observations.

The default `--bootstrap 2000 --seed 20261210` resamples runs independently within each algorithm, keeping each run's R and V together. Undefined ratios are blank. Intervals need at least two complete runs per algorithm. `bootstrap_valid` counts valid draws. For historical intervals use the full cohort before filtering the output. Draws follow sorted parameter and window keys, with runs ordered by dataset and name. Each first-update summary restarts the seed.

`plot-windows` checks the analysis receipt and writes `activity_windows_diagonal` and `activity_windows_antidiagonal` as PDF and PNG for the available slices, plus `window_plot_receipt.json`. Lines show the first four intervals, with the overlapping total retained in the tables. To inspect individual update times use `aggregate --legacy-coefficients` on the collection and select `step < 128` from `cell_time.csv`.

## Plateau figures

Default plotting produces two eight-page R/V books (one parameter pair per page, four p columns), two two-page R/V atlases, PNG page previews and a receipt. The symlog-y atlas is optional. Native time uses a symlog x-axis with the earliest rounds visible. Curves have no temporal smoothing or positive-value filtering; gray backgrounds mark loss of initial support. Symlog-y interval lower tails are clipped at zero only for display, while linear figures and numerical tables retain the original intervals. The plateau map displays durations, censored lower bounds, short/unresolved cells and excursion flags. Figures stay at the selected external output location.
