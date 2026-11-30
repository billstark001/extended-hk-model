# Mechanism figures

## Figure 1: two reproducible evolutionary pathways

The main-paper entry point draws the compact network-and-trajectory comparison:

```bash
python -m experiments.paper.mechanisms.pathway_formation.plot_baseline \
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

### Saved runs and simulation seeds

Both examples use Random recommendation, 500 agents, an initial random directed network with expected out-degree 15, confidence boundary `epsilon=0.45`, rewiring probability `q=0.025`, repost probability `p=0.1`, ten requested recommendations, and three retained posts. Opinions and opinion sums are stored in float64. The maximum allowed run length is 20,000 steps; the actual stored terminal step is `T`.

| Pathway | Raw directory name | Influence `alpha` | `Seed1` | `Seed2` |
| --- | --- | --- | --- | --- |
| PbS | `s_mech_pbs_repost_p01` | `0.05` | `0xb0a1dca8c417de98` | `0xcfe54037c77db20c` |
| SbP | `s_mech_sbp_repost_p01` | `0.005` | `0x8ba9afdaf5af1ff8` | `0xf736b76584551492` |

Both seed pairs use the simulator's `pcg64-dxsm-v1` algorithm. Simulation seeds and the force-layout seed serve different purposes and are recorded separately. Repeating the selected simulations reproduced the opinions, opinion sums, agent counts, events and checked graph states exactly in the verification environment.

To generate these two raw records in a new root, use the fixed design module with the built SMP executable:

```bash
python -m experiments.paper.mechanisms.pathway_formation.figure1_design \
  --run-dir RAWROOT \
  --smp-binary ../social-media-models/smp \
  --concurrency 2

python -m experiments.paper.mechanisms.pathway_formation.plot_baseline \
  --workspace RAWROOT \
  --output OUTPUTDIR
```

The run command uses `FIGURE1_CASES` and `figure1_tasks()` in `figure1_design.py`, independent of the other mechanism scenarios. Omitting `--smp-binary` uses the registered `SMP_BINARY_PATH`. The shared simulation runner records its frozen `plan.json`, executable/source binding and task journal under `RAWROOT/.paper-runtime/figure1/`. An existing matching completed run can be reused; metadata with different parameters or seeds is rejected.

### Time and index calculation

The normalized time is `t_n = t / t_a`. The active time `t_a` is recomputed using the existing activity definition with `active_threshold=0.98` and `min_inactive_value=0.75`; it differs from the stored terminal step `T`.

| Pathway | Verified `t_a` | Verified `T` | `T / t_a` |
| --- | --- | --- | --- |
| PbS | 679 | 870 | approximately 1.281 |
| SbP | 1962 | 3104 | approximately 1.582 |

The four network snapshots use `t_n = 0.1, 0.25, 0.5, 1`, mapped to `floor(t_n * t_a)` and measured directly at those integer steps. Thus the last network snapshot is at `t_a`, rather than at `T`. The requested normalized times and realized integer steps are distinguished in provenance.

The time-series panels retain the complete `[0,T]` history on a common normalized-time axis extending to 1.6. Each curve stops at its own `T/t_a`. The displayed snapshot points are evaluated directly from the saved state rather than interpolated from neighboring samples.

The state indices use the shared `MeasurementEvaluator`: the adopted clustered-reference complement for `I_p` and `I_s`, current edge-endpoint/user-weighted `I_h`, and the formal 4081-node binned KDE protocol. `I_w` uses the canonical adaptive trajectory samples over `[0,T]`, its chronological signed trapezoidal integral, and the endpoint completion `(1-I_p(T))*I_h(T)`. Adding the displayed snapshot measurements does not redefine the canonical integral. The verification values are approximately `I_w=0.417` for PbS and `I_w=0.930` for SbP.

### Figure and deterministic layout

The compact layout labels the top network row `(a1)`--`(a4)`, its index panel `(b)`, the bottom network row `(c1)`--`(c4)`, its index panel `(d)`, and the shared `I_p`--`I_h` panel `(e)`. All four sample times are marked in both time-series panels and all eight corresponding states in the shared pathway panel. Panel `(b)` retains its bottom spine while hiding its x ticks and x-axis title; panel `(d)` provides the common time label.

The PDF is authored at `0.95` of the manuscript text width for the current letter-paper, 2 cm margin template: 6.578937 by 2.35 inches (approximately 167.105 by 59.69 mm). It is intended for `width=0.95\textwidth` without cropping. The font family is serif with Computer Modern mathematics: base/axis labels 7.1 pt, network titles 7.2 pt, panel letters 8 pt, ticks 6.3 pt and sample-point labels 6.5 pt. The exported figure already has its final physical size.

Every network snapshot retains all 500 nodes and every directed follow tie. Arrowheads are omitted for readability; each rendered line still represents an actual directed tie. Node color shows the current opinion on the same fixed `[-1,1]` scale. No nodes or edges are removed to make the layouts appear segregated.

Force layout uses `networkx.spring_layout`, explicit `method="force"`, seed `42`, sorted node and edge insertion order, and a fixed warm-start sequence. Positions advance through the frozen normalized-time sequence `[0, 0.1, 0.15, 0.25, 0.5, 0.6, 1]`; only the four final-design times are displayed. The intermediate states preserve the selected design's position protocol and are not alternate output designs. The initial graph receives 50 iterations and later states 200 iterations, with threshold `1e-4`, scale 1 and center `(0,0)`. All network panels use the common coordinate range `[-1.08,1.08]`. The exact chronology, settings, package versions and input identities are recorded in provenance. Node positions are drawing coordinates, not additional model state.

### Separate supplementary landscapes

`plot_supplement` retains the observational KDE and frozen-state counterfactual-probe landscape comparison for the supplementary mechanism cases:

```bash
python -m experiments.paper.mechanisms.pathway_formation.plot_supplement \
  --landscape observational

python -m experiments.paper.mechanisms.pathway_formation.plot_supplement \
  --landscape probe
```

Probe input generation and its force/potential definitions are described in [`experiments/drift_probe/README.md`](../force_landscape/README.md). The analytic ideal-state landscape remains in `theory.force_landscape.plot`.

## Revised Figure 4

`plot_cluster_and_repost_revised.py` renders the complete revised Figure 4
(a–f), plus a separate 2×3 bridge supplement with OpinionM9 above StructureM9.
It reads completed paper statistics and the authenticated derived bridge
tables. It starts no simulations, bridge acquisition or per-run bridge analysis.
The original `plot_cluster_and_repost.py` remains a separate figure entry point.

### Complete revised Figure 4 on this machine

Run from the model checkout. Both supplied folders contain `stats-v3.sqlite`.
The three explicit analysis IDs pin compatible completed statistics. The eight
duplicate early-validation records in `primary` were removed on 2026-11-29;
all 24,566 formal records remain byte-for-byte unchanged. The
[cleanup record](../pathway_index/README.md#primary-statistics-cleanup-on-2026-11-29)
maps the old and current database hashes and the eight replacement identities.
All three source origins are selected explicitly.

```powershell
Set-Location 'D:/Research/extended-hk-model'
$Figure4Python = 'D:/Research/extended-hk-model/.venv/Scripts/python.exe'
$Figure4Output = 'E:/ResearchData/ehk/original/20261129/figure4-revised-lines'
& $Figure4Python -X utf8 -m experiments.paper.mechanisms.pathway_formation.plot_cluster_and_repost_revised `
  --database 'E:/ResearchData/ehk/original/20261127/data1/stats-v3.sqlite' `
  --database 'E:/ResearchData/ehk/original/20261127/primary/stats-v3.sqlite' `
  --origin original-data1 --origin original-data2 --origin original-data3 `
  --analysis-id e32a24899e6bb8f6c098bb1ad4fca71dcb31fde2af34a78fe0e76f390417094f `
  --analysis-id 877fd174178964f17d50daa03bb075e82405ae38ed09496013cab5769abe9edd `
  --analysis-id e499b1ab5ff7ddc6480c5578127996e1945eecfd78af2f9a605f0fb7b93a267e `
  --bridge-analysis 'E:/ResearchData/ehk/original/20261129/bridge-six-point-v2/analysis-recovered-20261129' `
  --output $Figure4Output
if ($LASTEXITCODE -ne 0) { throw 'Revised Figure 4 rendering failed' }
```

The main stem is `f_cluster_and_retweet_revised`; the supplement stem is
`f_bridge_dynamics_by_policy`. Each has PDF/PNG/SVG exports. The main stem also
has terminal-count, activity and bridge-summary CSV tables and a JSON receipt
recording source identities, coverage, weights and rendered-file hashes.
`--preview --output <directory>` remains an explicit incomplete-layout mode;
it accepts no source selection and reads neither statistics nor bridge inputs.

### Display and statistical units

Panels a–c retain the revised script's existing statistics and scope:
StructureM9 history=0 and OpinionM9 history=0/2/6, with each selected run equally
weighted. Panel b pools policies within each pathway/repost group; its bars
retain between-run population SD, and c retains the existing moving-curve
algorithm and band. Those history counts differ between policies.

Panels d–f use only the [fixed bridge study](../bridge_dynamics/README.md):
six parameter cells, history=0, the four planned p values and original repeats.
The line is the weighted empirical **median of per-simulation summaries**;
error bars show Q1–Q3, describing between-simulation spread rather than a
confidence interval. There are no individual-run dots or aggregate markers.
For d, each simulation's summary is its time-averaged bridge count, rather than
an instantaneous count. The across-simulation median does not change that
within-run definition.

The main figure pools OpinionM9 and StructureM9 with equal total weight for
each policy-by-parameter-cell stratum (12 strata). Valid simulations have equal
weight within each stratum. The supplement keeps the policies separate, each
with equal weight for its six cells. Missing support in any required stratum
makes that aggregate unavailable; it does not change the target mixture.
This pooling recomputes the mixture from run summaries, rather than averaging
the two policies' medians or quartiles. U/O/P retain their overlapping bridge
qualification meanings and channel colors; policy pooling does not merge or
sum these channels.

The first union-epoch H=128 window and known-onset, holder-balanced RMST through
16 native rounds retain the original unknown and censoring rules. Panel e uses
solid loss and dashed regeneration lines. The respective rates remain per
1,000 active and seen-inactive holder-rounds, so their denominators differ.
Panel d uses a log y axis fitted to the displayed Q1–Q3 range with padding;
its lower limit is positive when all displayed quartiles are positive. Actual
zero quartiles instead retain a zero-preserving symmetric-log axis. The
supplement uses one shared stock range for both policies. Panel e retains its
zero-preserving symmetric-log axis. Unsupported estimates
break a line; they are never plotted as zero. Coverage and missingness are
recorded in the bridge-summary CSV and receipt, including the one certified
unavailable slot among the 576 selected runs.

The command above was validated on 2026-11-29 with 36,854 a–c source records and
575/576 bridge records. It produced all six figure exports and three CSV tables
without rendering warnings. All 144 bridge summary rows were estimable under
the existing missing-support rules. PNG layouts were inspected and generated
figure/table hashes matched the receipt. No native data were collected or
per-simulation bridge estimators rerun during this validation.

After the eight-record cleanup, the same full command was rerun using the new
primary database SHA256. All three scientific CSVs were byte-identical to their
pre-cleanup exports; current receipts record the new database hash and each
stock axis's scale, limits and ticks. The main stock range is approximately
45–145; both supplementary stock panels share approximately 31–160. Both PNG
layouts were inspected. The related suite passed 78 tests and both renderer
files passed mypy. The cleanup record links the independent machine validation.
