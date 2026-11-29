# Figure 1: two reproducible evolutionary pathways

The main-paper entry point draws the compact network-and-trajectory comparison:

```bash
python -m experiments.paper.mechanism_cases.plot_baseline \
  --workspace RAWROOT \
  --output OUTPUTDIR
```

`RAWROOT` contains the two saved-run directories listed below. The command reads their raw opinions, follow graphs and metadata, recomputes the adopted indices, and generates the figure. It does not read the verification previews or their derived NPZ caches.

With no path arguments, input resolves through the `local_mech` workspace in the workspace manifest (`SIMULATION_WS_PATH`, default `sim_ws.json`); output is the registered `EHK_MECHANISM_OUTPUT_DIR` plus `figures`, default `outputs/experiments/paper/mechanism_cases/figures/`.

The output directory contains:

- `f_mech_map_baseline_cmp.pdf`;
- `f_mech_map_baseline_cmp.png`;
- `provenance.json`, describing the input records and numerical/rendering protocol.

This entry point has one final figure design. The former `--version` and `--landscape` options and the baseline NOD/FOD/potential figure are no longer part of it. Supplementary landscapes retain their separate entry point below.

## Saved runs and simulation seeds

Both examples use Random recommendation, 500 agents, an initial random directed network with expected out-degree 15, confidence boundary `epsilon=0.45`, rewiring probability `q=0.025`, repost probability `p=0.1`, ten requested recommendations, and three retained posts. Opinions and opinion sums are stored in float64. The maximum allowed run length is 20,000 steps; the actual stored terminal step is `T`.

| Pathway | Raw directory name | Influence `alpha` | `Seed1` | `Seed2` |
| --- | --- | --- | --- | --- |
| PbS | `s_mech_pbs_repost_p01` | `0.05` | `0xb0a1dca8c417de98` | `0xcfe54037c77db20c` |
| SbP | `s_mech_sbp_repost_p01` | `0.005` | `0x8ba9afdaf5af1ff8` | `0xf736b76584551492` |

Both seed pairs use the simulator's `pcg64-dxsm-v1` algorithm. Simulation seeds and the force-layout seed serve different purposes and are recorded separately. Repeating the selected simulations reproduced the opinions, opinion sums, agent counts, events and checked graph states exactly in the verification environment.

To generate these two raw records in a new root, use the fixed design module with the built SMP executable:

```bash
python -m experiments.paper.mechanism_cases.figure1_design \
  --run-dir RAWROOT \
  --smp-binary ../social-media-models/smp \
  --concurrency 2

python -m experiments.paper.mechanism_cases.plot_baseline \
  --workspace RAWROOT \
  --output OUTPUTDIR
```

The run command uses `FIGURE1_CASES` and `figure1_tasks()` in `figure1_design.py`, independent of the other mechanism scenarios. Omitting `--smp-binary` uses the registered `SMP_BINARY_PATH`. The shared simulation runner records its frozen `plan.json`, executable/source binding and task journal under `RAWROOT/.paper-runtime/figure1/`. An existing matching completed run can be reused; metadata with different parameters or seeds is rejected.

## Time and index calculation

The normalized time is `t_n = t / t_a`. The active time `t_a` is recomputed using the existing activity definition with `active_threshold=0.98` and `min_inactive_value=0.75`; it differs from the stored terminal step `T`.

| Pathway | Verified `t_a` | Verified `T` | `T / t_a` |
| --- | --- | --- | --- |
| PbS | 679 | 870 | approximately 1.281 |
| SbP | 1962 | 3104 | approximately 1.582 |

The four network snapshots use `t_n = 0.1, 0.25, 0.5, 1`, mapped to `floor(t_n * t_a)` and measured directly at those integer steps. Thus the last network snapshot is at `t_a`, rather than at `T`. The requested normalized times and realized integer steps are distinguished in provenance.

The time-series panels retain the complete `[0,T]` history on a common normalized-time axis extending to 1.6. Each curve stops at its own `T/t_a`. The displayed snapshot points are evaluated directly from the saved state rather than interpolated from neighboring samples.

The state indices use the shared `MeasurementEvaluator`: the adopted clustered-reference complement for `I_p` and `I_s`, current edge-endpoint/user-weighted `I_h`, and the formal 4081-node binned KDE protocol. `I_w` uses the canonical adaptive trajectory samples over `[0,T]`, its chronological signed trapezoidal integral, and the endpoint completion `(1-I_p(T))*I_h(T)`. Adding the displayed snapshot measurements does not redefine the canonical integral. The verification values are approximately `I_w=0.417` for PbS and `I_w=0.930` for SbP.

## Figure and deterministic layout

The compact layout labels the top network row `(a1)`--`(a4)`, its index panel `(b)`, the bottom network row `(c1)`--`(c4)`, its index panel `(d)`, and the shared `I_p`--`I_h` panel `(e)`. All four sample times are marked in both time-series panels and all eight corresponding states in the shared pathway panel. Panel `(b)` retains its bottom spine while hiding its x ticks and x-axis title; panel `(d)` provides the common time label.

The PDF is authored at `0.95` of the manuscript text width for the current letter-paper, 2 cm margin template: 6.578937 by 2.35 inches (approximately 167.105 by 59.69 mm). It is intended for `width=0.95\textwidth` without cropping. The font family is serif with Computer Modern mathematics: base/axis labels 7.1 pt, network titles 7.2 pt, panel letters 8 pt, ticks 6.3 pt and sample-point labels 6.5 pt. The exported figure already has its final physical size.

Every network snapshot retains all 500 nodes and every directed follow tie. Arrowheads are omitted for readability; each rendered line still represents an actual directed tie. Node color shows the current opinion on the same fixed `[-1,1]` scale. No nodes or edges are removed to make the layouts appear segregated.

Force layout uses `networkx.spring_layout`, explicit `method="force"`, seed `42`, sorted node and edge insertion order, and a fixed warm-start sequence. Positions advance through the frozen normalized-time sequence `[0, 0.1, 0.15, 0.25, 0.5, 0.6, 1]`; only the four final-design times are displayed. The intermediate states preserve the selected design's position protocol and are not alternate output designs. The initial graph receives 50 iterations and later states 200 iterations, with threshold `1e-4`, scale 1 and center `(0,0)`. All network panels use the common coordinate range `[-1.08,1.08]`. The exact chronology, settings, package versions and input identities are recorded in provenance. Node positions are drawing coordinates, not additional model state.

## Separate supplementary landscapes

`plot_supplement` retains the observational KDE and frozen-state counterfactual-probe landscape comparison for the supplementary mechanism cases:

```bash
python -m experiments.paper.mechanism_cases.plot_supplement \
  --landscape observational

python -m experiments.paper.mechanism_cases.plot_supplement \
  --landscape probe
```

Probe input generation and its force/potential definitions are described in [`experiments/drift_probe/README.md`](../../drift_probe/README.md). The analytic ideal-state landscape remains in `theory.force_landscape.plot`.
