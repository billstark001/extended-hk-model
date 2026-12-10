# Pathway formation and process controls

This study owns the paired full/q-zero/alpha-zero mechanism control, [Figure 1](FIGURE1.md), and the [SVG pathway and bridge schematics](illustrations/README.md). Canonical generation of the historical mechanism case list uses `python -m experiments.paper.run pathway_cases`; general seeded-run and data selection instructions are in the [reproduction guide](../../../../docs/paper-reproduction.md).

## Paired process controls

This independent design contains four existing mechanism cases (`baseline_pbs`, `baseline_sbp`, `baseline`, `op_recsys`), 12 independent repeats, and three arms per initial state: the full model, `q=0`, and `alpha=0`. No observation is labeled PbS/SbP merely from its case name. All arms share the initial graph, opinions, retained posts and complete RNG state, checked from step-zero checkpoints. They run to a common fixed horizon of 2048 steps, even when a control has stopped changing. Defaults are 500 nodes and expected out-degree 15.

The design saves ordinary SMP raw histories, rewiring/repost events, float64 opinions and opinion sums, plus full recovery checkpoints at fixed steps `0,16,64,256,1024,2048`. Recommendations and repost generation remain active in both controls. `q=0` removes tie replacement; `alpha=0` removes opinion movement. The arms share their root streams, rather than assuming identical process draws after their dynamics diverge.

```sh
PYTHONPATH=src:. python -m experiments.paper.mechanisms.pathway_formation plan
PYTHONPATH=src:. python -m experiments.paper.mechanisms.pathway_formation freeze --directory /path/to/controls
PYTHONPATH=src:. python -m experiments.paper.mechanisms.pathway_formation run --directory /path/to/controls --concurrency 4
PYTHONPATH=src:. python -m experiments.paper.mechanisms.pathway_formation analyze --directory /path/to/controls --concurrency 4
PYTHONPATH=src:. python -m experiments.paper.mechanisms.pathway_formation plot --directory /path/to/controls
```

`run` reuses an existing frozen design when no design overrides are supplied. For a small transport test, add `--cases baseline --replicates 1 --nodes 16 --follow-count 4 --horizon 16 --snapshot-steps 0 4 8 16` when freezing. This is a workflow test, not evidence for the 500-node scientific results.

`analyze` commits each completed arm to SQLite and reuses it only when its raw-input identity, frozen plan, metric protocol and implementation hashes match. `--concurrency` selects parallel arm workers; a single writer commits their results. Repeating the command resumes after interruption or an arm failure. `--force` recomputes every arm. Both snapshot export and arm analysis print progress. Snapshot export reuses verified checkpoint hashes and persisted states; plotting reads those states directly from SQLite.

`analyze` recomputes the paper's revised `I_p,I_s,I_h,I_w` using actual raw metadata and the shared analysis implementation. It writes adaptive observation grids and full-trajectory indices to `analysis/`. `I_w` includes `(1-I_p(T))*I_h(T)` by default; `analyze --no-endpoint-complement` selects the observed integral alone. The choice is stored in the analysis receipt and statistics protocol. It does not impose new `P/E` measures or a first-passage classification. Network inputs are independent of these metrics: the dataset `analysis.sqlite` stores a `controls.index` document and `controls.snapshots` documents containing `step`, `node_ids`, `opinions`, the complete directed `edges`, and retained `posts` grouped by sharing account (with the original post author data preserved). `plot` previews those networks using one fixed initial layout per paired state. Checkpoint/source hashes accompany every snapshot. Scalar/trajectory tables and their metric receipt live in `analysis/analysis.sqlite`; CSV files are reviewable exports. No CSV or gzip-JSON cache is read during plotting. Choosing representative pathway figures requires inspecting the completed full-model trajectories, rather than selecting examples using a control's changed dynamics.
