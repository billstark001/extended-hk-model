# Long-trajectory recommendation implementation sensitivity

This guide describes the current schema-5 recommendation implementation, concentration and noise study. It owns its protocol, execution, tables and figures and does not adopt older six/nine-arm observations. The separate explicit [`completed-20261120` source-generation design](HISTORICAL_DESIGN.md) restores the 496-group/nine-arm scientific configuration for the older manuscript layouts, with new schema-6 plans and actual producer bindings. Default current generation remains 7,056 paths; no observation or algorithm-name alias joins the designs.

## Scientific scope

The nine core `(alpha,q)` cells are `(.01,.30),(.03,.10),(.05,.05),(.10,.03), (.30,.01),(.01,.10),(.03,.30),(.10,.01),(.30,.03)`. Each combines `p=0,.1,.25` and 16 initial states: 432 groups. Core epsilon is .45, history is 0. Four one-factor conditions at `(alpha,q,p)=(.05,.05,.1)` vary epsilon to .35/.55 or history to 2/6: another 64 groups. The two sensitivity axes are not crossed. Core and sensitivity results remain separate.

All arms use 500 agents, a directed ER graph with expected out-degree 15, initial opinions uniform on [-1,1], and ten recommendation slots. Every arm runs for at most **20,000 completed updates or natural stopping**. Natural stopping requires no rewiring and maximum opinion change below 1e-7 for more than 60 consecutive rounds. The run retains its actual final state and stop reason, including the last partial 16-round observation interval. Cap-reaching runs are retained. No post-stop observations or fictitious exposure are added. This duration belongs to this study; staged/timing protocols are unchanged.

| Main arms per group | Explicit parameters | Count |
|---|---|---:|
| Random | Uniform baseline | 1 |
| Opinion, OpinionM9 | Query-opinion noise .1 | 2 |
| Structure, StructureM9 | Ranked-score noise .1 | 2 |
| OpinionRandom | zeta=1,4,16 crossed with score sigma=0,.1 | 6 |
| StructureRandom | zeta=1,4,16; no effective score-noise factor | 3 |

There are 14 main arms in each of 496 groups: **6,944 trajectories**. Only the 16 core groups at `(.05,.05,p=.1,epsilon=.45,history=0)` additionally contain four zero-noise ranked/M9 controls and OpinionRandom sigma=2 at each zeta: seven local arms, **112 additional trajectories**, **7,056 total**. Local controls are explicit in the frozen protocol and task-level coverage; other groups are complete with fourteen arms. Random is shared across both families and is not duplicated.

M9 requests one uniform exploration slot and nine ranked slots. Weighted policies use `RandomRatio=0`, recommendation `Tolerance=.4` and cache enabled. The recommendation window is separate from HK epsilon. OpinionRandom uses `b=max(1-abs(x_i-x_j)/.4,0)`, `w=max(b+(1-2*b)*eta,0)^zeta`, `eta~N(0,sigma^2)`. Noise .1 here is not equivalent to query-opinion noise .1 in Opinion. The sigma=2 arms diagnose the former default rather than defining the new main noise scale. This experiment supplies explicit parameters and does not change the simulator's global defaults.

Current StructureRandom samples using raw two-hop counts raised to zeta; its inherited `NoiseStd` is not used by its recommendation path. Its configuration sets that inactive parameter to zero, and tables record effective score noise as missing. A new noisy StructureRandom would be a separately defined mechanism. Zeta=16 is concentrated weighted sampling, not an alias for ranked recommendation. History-post selection and candidate support remain part of each implementation.

Seeds use namespace 2, independent of staged/timing. Arms in a group share their initialized physical state and RNG certificate; changing noise/algorithm changes later draw consumption. Epsilon/history conditions share their declared core initialization seed. Matching does not assert identical draws after divergence. The runtime checks each arm's actual initialization checkpoint against its group.

## Build and execute

Use an SMP executable from Go `main` including `bc2fc2d` (based on `864f6bb`), which adds natural-stop research endpoint/window support. The observation patch appends a true final endpoint without changing dynamics. An older binary that omits the final interval is rejected by the Python validation.

From the model repository in PowerShell:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
New-Item -ItemType Directory -Force E:/ResearchData/ehk/runtime | Out-Null
go -C D:/Research/social-media-models build -trimpath `
  -o E:/ResearchData/ehk/runtime/smp-current.exe ./cmd/smp
python -m experiments.paper.sensitivity.recommender_variants.study --plan-only
python -m experiments.paper.sensitivity.recommender_variants.study `
  E:/ResearchData/ehk/sensitivity/recommender-variants-long-v5 `
  --smp-binary E:/ResearchData/ehk/runtime/smp-current.exe --concurrency 4
```

The plan records the main/local registries, seeds, cap and stopping mode. Executable SHA is bound to every arm. Repeating the same command recovers only authenticated records from that plan and executable. Changed protocol/binary requires a new directory. Run one scheduler per dataset. Full raw state histories, rewiring/repost events and interval exposure counters remain in the dataset.

## Analysis

```powershell
python -m experiments.paper.sensitivity.recommender_variants.plot `
  E:/ResearchData/ehk/sensitivity/recommender-variants-long-v5 --tables-only
```

To additionally calculate canonical `I_p/I_s/I_h/I_w` on every complete raw trajectory, export an authenticated bundle and run metric alignment. Both the fourteen main arms and the seven task-local controls retain their own recorded recommendation parameters. Naturally stopped paths use their actual endpoints.

```powershell
$Dataset = 'E:/ResearchData/ehk/sensitivity/recommender-variants-long-v5'
$Bundle = "$Dataset-bundle"
$Preparation = "$Dataset-metric-preparation"
$Metrics = "$Dataset-metrics"
python -m tools.paper_records.bundle export --dataset $Dataset --output $Bundle --require-complete
python -m experiments.paper.validation.pathway_metrics.alignment prepare --bundle $Bundle --output $Preparation
python -m experiments.paper.validation.pathway_metrics.alignment.run --preparation $Preparation --output $Metrics --concurrency 4
```

Tables include runs, actual stops, trajectories, arm/task coverage, comparisons to Random and within-family M9, noise controls and `factor_effects`. The latter reports OpinionRandom concentration at both main noise levels, its noise effect at each zeta and interactions; StructureRandom concentration; and local sigma=2 diagnostics. Every contrast uses its own matched tasks and reports n. Local diagnostics are never pooled as if planned across the full grid. Pairing occurs at initialization; endpoints can occur at different natural stopping times. Exposure rates use actual updates and actual shown contents.

Long-trajectory tables can exceed SQLite's per-value size limit if serialized as a single JSON document. The shared table service writes large tables in content-addressed chunks of 4,096 rows and publishes their column/order/count index only after all chunks commit. Readers and metric manifests authenticate every referenced chunk. CSV files remain exports, and original simulation observations are unchanged.

After a complete bundle has been exported, `python -m experiments.paper.sensitivity.recommender_variants.plot --from-bundle BUNDLE --output FIGURES` renders its authenticated prepared tables without recalculating raw observations. Existing analysis tables at the output must match the selected bundle. `render_manifest.json` records the bundle, table and renderer identities and every generated PDF/PNG. Zero-noise controls compare each ranked arm with its own noisy counterpart; local sigma=2 cells outside the planned central condition are marked as unplanned, not zero effects. Review summaries display each contrast's actual n.

The report keeps P/E, first-passage labels, terminal components and KDE peak counts distinct from the I_h/I_p/I_s/I_w measurement family. In particular, sigma=0 can remove candidates outside the recommendation window; fill and compatible/cross-group exposure help explain the resulting dynamics.

For portable review figures, export a current schema-5 bundle, then run:

```powershell
python -m tools.paper_records.bundle export --dataset DATASET --output BUNDLE --require-complete
python -m experiments.paper.sensitivity.recommender_variants.variants_review prepare --bundle BUNDLE --output REVIEW
python -m experiments.paper.sensitivity.recommender_variants.variants_review compose --directory REVIEW
```

The main review cohort requires all fourteen main arms for the same task. Local diagnostic estimates retain their smaller planned cohort. Figure payloads and layouts use schema 2; earlier payloads are not accepted.

## Single-file offline gallery

`python -m experiments.paper.sensitivity.recommender_variants.gallery --analysis ANALYSIS --review REVIEW --metrics METRICS --output sensitivity-offline.html` verifies the published PNG/PDF/SVG hashes and embeds the original files, styles, script, source inventory and analysis-status snapshot in a single HTML document. It provides scope/type/search filters, pagination, image enlargement and original-file downloads without external resources. `--metrics` is optional: completed canonical report figures are included only after the report completes; an unfinished metric run is labelled separately. Status is a file snapshot, not a process-liveness check: an interrupted job may leave `running` in its last receipt. The embedded inventory can be downloaded from the gallery. Packaging does not rerun or remeasure trajectories. The full 196-figure analysis plus six review figures and their PDF/SVG originals produces a file of about 65 MiB, kept outside Git with the other generated outputs.

## Manuscript sensitivity figures

The formal renderer reads the completed canonical metric preparation and result generation, independently of the manuscript checkout:

```powershell
$Dataset = 'E:/ResearchData/ehk/sensitivity/recommender-variants-long-v5-concurrency'
python -m experiments.paper.sensitivity.recommender_variants.publication `
  --preparation "$Dataset-metric-preparation" --metrics "$Dataset-metrics" `
  --output 'E:/ResearchData/ehk/reports/20261203-recommender-variants-publication'
```

It selects only the five matched conditions at `alpha=q=.05,p=.1`, with 16 common initialization seeds and all fourteen main arms (1,120 distinct paths). The central condition's seven local diagnostics are excluded. Outputs are:

* `recommender_variants_metrics`: 3 policy/noise rows by 4 metric columns (`I_w`, endpoint `P(T)`, formation AUC of `I_s`, terminal closed triads). Five condition series show means and 95% Student t intervals across seeds. Epsilon `.35/.55` use dashed/dash-dot lines; the three epsilon `.45` history conditions use different solid colors. Lines form two separate segments: weighted zeta `1` → `4` → `16`, and Ranked → M9. Random remains independent.
* `recommender_variants_terminal_peaks`: 5 condition rows by 3 policy/noise columns, with 100% bars for 1, 2 and at least 3 final KDE opinion peaks, following the categories and palette of manuscript Figure 4a. Each bar pools pathways at fixed `p=.1` and weights the 16 initial states equally.

Both figures retain Random, Ranked and M9 as distinct reference categories. In the metric figure Ranked and M9 are connected only to each other, with a gap between this pair and the weighted series; Random is not connected. The opinion score-noise factor belongs only to weighted sampling: the two opinion rows/columns share the main Ranked/M9 references with query noise `.1`. Structure-weighted score noise is inactive; its ranked references retain their main score noise `.1`. Zero-noise ranked controls are not substituted in just the central condition.

Formation AUC uses the canonical adaptive `I_s` curve and the manuscript activity clock `t_a` (first crossing of `max(.98*I_s(T),.75)`, integer-interpolated, or the actual final step if absent). It integrates the piecewise-linear curve against `t/t_a` on `[0,1]`. Missing adaptive states are measured from saved raw states with the same canonical metric protocol; simulations are never relaunched. Terminal closed triads use the saved actual endpoint network and the paper's directed transitive two-path counting convention. New measurements are cached outside Git, with input and implementation hashes.

The canonical per-path derivations use the shared `DocumentWriter`/`DocumentStore` in `data/analysis.sqlite`, with typed receipts, a frozen source/configuration identity, transactional commits and a sealed completion generation. Workers do not own SQLite writers. The completed collection's authenticated index table is streamed through the common chunked-table infrastructure to verify reused canonical observations. Numerical identities bind the metric protocol and helper implementations; storage or layout edits do not by themselves invalidate values.

`analysis.sqlite` at the figure-output root stores the canonical observations, metric summaries and peak proportions through the same `write_table` service as the other paper studies. Rendering reads these committed tables back with `read_table`; CSV files are exports. Scientific inputs are frozen in `publication_inputs.json`, and SQLite documents retain input, source and render receipts. Both databases are sealed before their hashes are published.

The output also includes PDF, 300 dpi PNG and SVG, captions and `render_manifest.json` with source, table and output hashes. The output must be separate from the preparation and metric inputs. Repeating the command reuses only matching SQLite receipts. There is no automatic JSON or CSV data fallback. The explicit `--import-json-cache LEGACY_RENDER_MANIFEST` operation can promote an initial cache from this renderer only after verifying that complete manifest, the canonical source generation, path identities and payload hashes; import provenance is committed to SQLite. Ordinary rendering does not read those JSON cache files.

## Historical manuscript endpoint table

The endpoint table `t_recommender_variants_endpoints.tex` belongs to the original
nine-arm, fixed-2048-step study. It is not a summary of the current fourteen-arm
long-run experiment. Export it directly from an explicitly selected saved analysis
CSV, without a simulator, raw trajectories, or a manuscript checkout:

```bash
python -m experiments.paper.sensitivity.recommender_variants.manuscript_table \
  --runs-csv outputs/paper/recommendation_manuscript/opinion_random_factorial_complete/data/tables/runs.csv.gz \
  --output outputs/paper/manuscript_tables
```

This local original-observation bundle has plan fingerprint
`62d3fc74502255e2ee65d4f94da546115d1290b8ffeb0096dfd906f2fe211767`;
its `data/manifest.json` authenticates the saved plan, observations and CSVs.
The exporter requires all 496 matched nine-arm tasks and their 16-repeat design,
and rejects the current arm registry or a different horizon. Endpoint means and
consensus counts use 432 core tasks per arm; PbS/SbP counts use the 48 core tasks
at `alpha=q=.05`, pooling the three repost probabilities. It averages the saved
endpoint measurements and counts the saved confidence-component/threshold-order
labels; it does not recalculate either classification. The output is a bare
booktabs tabular plus a source/hash receipt. Captions and labels belong to the
manuscript. No input search or fallback is performed.

For an already authenticated bundle accepted by `variants_review prepare`, add
`--design completed-20261120 --manuscript-table` to that existing entry point to
export the same table beside the matched analysis tables. A newly generated
schema-6 cohort retains its own source identity and can produce different
numerical results; it never acquires the original bundle's observations or hash.

## Short preparation check

```powershell
python -m experiments.paper.sensitivity.recommender_variants.smoke --smp-binary SMP_EXECUTABLE
```

This uses twelve nodes, two updates, one ordinary group and one local group (14+21 arms), writes/reads the real native records, exports analysis tables and checks canonical metric alignment on all 35 paths. An additional no-change case checks natural stopping at step 61, including the 13-round final partial window. All smoke outputs live in a temporary directory and are removed on success or failure. It never starts the formal design.

Preparation verified on 2026-12-01: all 35 short native trajectories were written, read and analysed, including portable export, canonical metric collection/alignment and reporting for the main and local arms; the independent natural-stop check ended at 61 with its true 13-round final window. All smoke outputs were removed automatically. This is workflow verification, not evidence about long-run scientific effects.
