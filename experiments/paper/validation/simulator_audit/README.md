# Three-version simulator experiment

This experiment compares three real runtime source trees over complete, paired-initial-state trajectories. It imposes no effect-size, equivalence or full-main-scan rerun gate. Schema 2 is a new experiment; old audit result reading and old command aliases are not supported.

| Build | Source | Meaning |
|---|---|---|
| `march` | `17e1f41` on `repro/202603-58f8a49-deterministic`, based on `58f8a49` | Reconstructed March representative with explicit deterministic RNG/enumeration patch; not an authenticated data3 producer |
| `pre_fix` | `6173370`, parent of `291c99c` | Immediately before per-query uniform exact-tie sampling |
| `current` | Go `main` at preparation, `bc2fc2d` | Current runtime, including the natural-terminal observation patch on top of `864f6bb` |

The runtime is linked, never copied into the model repository. March uses its small `cmd/repro-audit` command; the two modern versions use this experiment's native adapter linked to each actual runtime through a Go module replacement. The adapters only initialize, invoke real `SMPModel.Step`, certify state and record output. HK updates, recommendations, history selection and caches remain owned by each selected runtime. Build manifests freeze complete production Go file hashes (including any local patch files), tracked patch hash, actual Git HEAD, Go version, executable hash and build info. The prepared March and current source trees are committed; subsequent local changes are recorded and invalidate reuse in a frozen study.

## Scientific design

- Six `(alpha,q)` points: `(.005,.005),(.01,.10),(.03,.10),(.05,.05),(.10,.03),(.30,.30)`.
- Repost probability `p=0,.1,.25,.5`.
- Settings `St0,Op0,Op2,Op6`: StructureM9 history 0; OpinionM9 history 0/2/6.
- Eight independent seed blocks: `6*4*4*8=768` conditions, three builds each, **2,304 trajectories**.
- `N=500`, directed ER graph with expected initial outdegree 15, opinions uniform on `[-1,1]`, confidence radius `.45`, ten slots, noise `.1`, M9 uniform fraction `.1`, Structure cache enabled.
- Cap **20,000 completed updates or natural stop**: zero successful rewires and maximum opinion change below `1e-7` for 61 successive updates. Cap-reaching runs remain valid censored outcomes, with actual reason/step.

Eight deterministic fixture files are reused across all points, repost levels, settings and builds. Independent fixture and process seeds derive from the declared namespace. Certificates are exported from the actual initialized model: all nodes (including isolated nodes), edges, float64 opinions, retained posts, counters, sums and completed step zero. These physical certificates must match across all three versions. Actual RNG states must match between the modern pair; March RNG states are independently certified, with no false cross-era stream equivalence claim. No recommender cache crosses build boundaries.

The March patch preserves its original score comparators and cache lifecycle. Seeded replay of formerly unspecified graph/map enumeration is a reconstruction choice, documented in that branch. It must not be described as recovering the exact data3 code, seed, trajectory or original distribution of runtime map orders. March-to-current differences include intervening implementation evolution; pre-fix-to-current also needs the recorded intervening changes considered.

## Prepare and run

Run from the model repository, using distinct new E-drive directories:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m experiments.paper.validation.simulator_audit --plan-only

python -m experiments.paper.validation.simulator_audit `
  --output E:/ResearchData/ehk/validation/20261201/three-version-full `
  --march-source D:/Research/social-media-models-march-repro `
  --pre-fix-source E:/ResearchData/ehk/validation/20261201/runtime/source-before-ties `
  --current-source D:/Research/social-media-models --concurrency 1
```

Compilation is automatic and its duration is saved separately. Source/binary, study, machine/timing mode and metric identities are immutable in a given root. Repeat an identical command to authenticate and reuse completed records; cached records retain their original execution timings, never cache-lookup durations. Use a new directory when any source, scientific protocol or numerical dependency changes. Old results are neither relabeled nor migrated into this experiment.

Before starting, ensure the March worktree is on `repro/202603-58f8a49-deterministic` (`17e1f41`) and contains `cmd/repro-audit`; checking out current `main` there removes the required historical command. The runner rejects a missing March command explicitly. Each build writes its commands and compiler diagnostics to `runtime/<build>/build.log`, including failed builds.

`--pilot` selects `(.05,.05)` with the first four blocks, all p/settings: 192 trajectories. It is a separately frozen selected study; use a separate root. `--pilot --replicates 8` produces 384 trajectories at that point. `--smoke` selects one block, `(.05,.05),p=.1`, all four settings and three builds, with a cap of sixteen updates: twelve short trajectories. Smoke artifacts belong in a disposable temporary directory and are removed after checks. These options do not alter the full design. Smoke verifies execution only, not scientific effect sizes; full and pilot are explicit long-running campaigns.

## Histories, metrics and timing

Each `runs/<condition>/<build>/history.jsonl.gz` contains an actual initial certificate, **every update's float64 opinions and successful rewiring delta**, and the actual natural/cap terminal receipt. Proposed no-op rewires are excluded and the ledger count is checked against the runtime's successful count. Any saved completed step can be reconstructed, including backward adaptive sampling queries; trajectories are never padded past natural stop.

All three versions are measured by the same current `MeasurementEvaluator`, canonical adaptive tolerance `.01` / maximum interval 512, B4081 KDE and endpoint-completed signed `I_w`. Metric source and numerical dependency versions are frozen. Current native `observables.MeasurePathway` measures endpoint P/E from all versions' frozen states; it does not query a recommender. No cadence-16 approximation is presented as canonical I_w, and no P/E first-passage result is claimed by this endpoint-only output.

`analysis.sqlite` includes runs, adaptive trajectories, endpoint per-node degrees, all three paired version contrasts, exact physical first-divergence diagnostics, timing by build/cell and separate compilation timings. CSV exports are under `tables/`. Main outputs include terminal Ip/Is/Ih, Iw, canonical activity time, opinion peaks/variance, successful rewires and mean rewiring step, directed transitive triads, degree dispersion and endpoint P/E. Conditions and initial-state blocks are the grouping variables, not post-treatment Iw classifications. A seed block, rather than every treatment arm, is a repeat.

`first_divergence.csv` compares every actual saved update until the first opinion and graph differences are both known, or the common prefix ends. Exact float64 opinion differences and directed edge-set differences are reported separately from different stopping lengths. `compared_through` discloses early diagnostic termination. This is not a material-effect gate or an adaptive-grid estimate. The runtime APIs do not expose nonperturbing real-trajectory exact-tie counters; this experiment does **not** claim to measure their frequency or prove that all actual trajectories exercise the repaired tie path. The separate synthetic ID test establishes the diagnostic contrast only.

Every run retains:

- `wall_seconds`: Python-measured launch/transport/gzip completion time;
- `native_seconds`: native initialization, stepping and output time;
- `model_seconds`: sum of real Step call durations (including required runtime collection/event logging, excluding JSON encoding);
- measurement time and actual update count; all three execution clocks per step.

Build and cell summaries contain `n`, means, sample standard deviations, mean per-run per-step times and total-model-time / total-steps. Compilation is never included in execution means. Default `--concurrency 1` and native `GOMAXPROCS=1` provide serial execution; concurrent campaigns are explicitly marked. These are operational run timings, not a prespecified performance equivalence test. Natural stopping and differing dynamics can alter total work, so total duration alone is insufficient for a solver speed claim.

The exact-tie ID-permutation diagnostic is separately available via `python -m experiments.paper.validation.simulator_audit.id_check --output ... --pre-fix-source ... --current-source ...`; it is not silently rerun for every trajectory and does not pretend to test the March API with modern contracts.

## Plot completed experiments

`python -m experiments.paper.validation.simulator_audit.figures --dataset DATASET --output FIGURES` authenticates the completed full-study SQLite database and renders PDF/PNG figures without rebuilding or rerunning any solver. It exports paired canonical-index and network comparisons, cell maps, physical divergence, operational timing/stopping, in-degree distributions and prespecified first-seed trajectory examples, with derived tables in `summary.sqlite` and CSV. Across-cell intervals average within each of the eight independent seed blocks first; neither treatment cells nor individual nodes become additional independent repeats. The renderer lives below `figures/`, outside the frozen simulation-source inventory.

## Review the Op6 endpoint outlier

`figures.anomaly` examines the selected `alpha=.01, q=.1, p=.5, Op6` cell using all eight seed blocks and all three builds. It authenticates each saved request, compressed history, measurement and initial certificate; validates every saved update and replays successful rewires; recomputes each endpoint I_p using the recorded measurement seed, exact KDE and B8161; and repeats measurement subsampling with 20 seeds on the same terminal opinions. This last calculation varies measurement randomness, not simulation randomness. It exports confidence components, KDE modes and basin masses, late opinion drift, signed pathway-area/completion decomposition, unadjusted paired intervals, nearby parameter summaries and PDF/PNG figures. The snapshot mode count uses a 500-step grid; its first occurrence is not an exact event time. History figures use every 32nd saved update with the same agent ordering across builds within each seed block; endpoints are never padded.

```powershell
python -m experiments.paper.validation.simulator_audit.figures.anomaly `
  --dataset E:/ResearchData/ehk/validation/20261201/three-version-full-concurrency `
  --output E:/ResearchData/ehk/validation/20261201/three-version-full-concurrency-op6-review `
  --archived-statistics E:/ResearchData/ehk/original/20261127/primary/stats-v3.sqlite `
  --archived-statistics E:/ResearchData/ehk/original/20261127/data1/stats-v3.sqlite
```

Archived statistics are optional read-only contextual evidence from separate original runs, not paired controls. Repeated inputs select the current complete, non-stale records and reject duplicate origin/run identities. The review does not launch extra simulations, extend cap-reaching runs or infer fully converged states from current opinion gaps. Authenticate the collected tables and figures with `verification.json`; `--render-only` verifies the saved review outputs before redrawing its figures. `RESULTS.md` explains the selected cell, RNG coupling and actual main-scan plotting scope; `index.html` links all six PDF/PNG figure groups.

RNG organization differs between the March reconstruction (a global PCG stream plus traversal and original private generators) and the modern named-stream pool. Their root seed labels do not establish common random draws. The modern pre-fix/current initial RNG certificates are equal, but new recommendation choices and draw consumption can desynchronize later streams. A single paired trajectory difference therefore does not isolate a change in the ensemble distribution. This post hoc cell review is exploratory; it must retain all blocks, finite-horizon outcomes and the multi-polar limitation of I_p rather than treating low I_p as consensus or I_w stability as endpoint equivalence.

## Paper comparison of the March and current builds

The paper-facing `figures.paper_comparison` entry selects only `march` and `current` from the frozen full study: 768 paired conditions, 1,536 trajectories, 96 parameter cells and eight independent fixture/process-seed blocks. It validates complete coverage, common physical initialization, the frozen analysis hash and the authenticated case-review opinions before rendering. The source lives below `figures/` and does not change simulation or measurement identities.

```powershell
python -m experiments.paper.validation.simulator_audit.figures.paper_comparison `
  --dataset E:/ResearchData/ehk/validation/20261201/three-version-full-concurrency `
  --case-review E:/ResearchData/ehk/validation/20261201/three-version-full-concurrency-op6-review `
  --output E:/ResearchData/ehk/validation/20261201/two-version-paper-comparison
```

The 2-by-3 figure uses the paper's shared serif/Computer Modern style and 12-inch canvas. Panels (a–c) compare cell means of I_w, terminal I_p and directed transitive closures, with identity lines; triad axes follow the main paper's logarithmic range. Panel (d) retains the full empirical distribution of absolute individual I_w changes, including the largest difference. Panels (e–f) show the post hoc Op6 r04 example's canonical trajectory and endpoint opinion density. The example illustrates persistent three-mode opinions within the 20,000-step window; it is not a random representative or an isolated test of RNG changes.

Compact exports include all four canonical indices, network/rewiring summaries, eight-block paired intervals, cutoff agreement, endpoint peak transitions and the opinion-minus-structure contrasts at each alpha/q point. These contrasts pool p and the original history design: St0 versus Op0/Op2/Op6. Confidence intervals describe eight independent block means over the fixed cells, not 768 independent initializations. The six points do not cover the strongest influence-dominant region of the original scan. The evidence supports consistency of the tested pathway/network summaries and retains realization-sensitive exceptions; no prespecified statistical equivalence margin or causal attribution to RNG alone is claimed. `figure_manifest.json` records the selected two source revisions, binary hashes, inputs, renderer and output hashes. Paper-side figures, compact tables and an uninserted Markdown draft are retained in `artifacts/ehk_simulator_versions_20261202` in the paper repository.
