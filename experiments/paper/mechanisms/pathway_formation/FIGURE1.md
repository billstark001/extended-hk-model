# Figure 1: reproducible pathway examples

## Run both examples or reuse an archive

Run from the model checkout with the [microscopic runtime and plotting dependencies](../../../../docs/runtime-dependencies.md). For a new experiment, choose an empty raw directory, the compiled SMP executable and a separate figure directory. The combined command runs both fixed designs, checks completion and renders the saved results.

```bash
python -m experiments.paper.mechanisms.pathway_formation.figure1 \
  --run-dir RAWROOT --smp-binary BINARY --output OUTPUTDIR --concurrency 2
```

For an archived experiment, set `RAWROOT` to the directory immediately containing the two `s_mech_*` directories. This example uses the `runs` subdirectory under `mechanisms/pathway_formation`. Set `EHK_CATALOG` to the archive's `catalog.json` when the output is on a different Windows drive. The catalog must register the dataset containing the runs, as described in the [portable-data guide](../../../../docs/portable-data.md).

```bash
python -m experiments.paper.mechanisms.pathway_formation.figure1 \
  --from-archive RAWROOT --output OUTPUTDIR
```

Archive mode reads finished trajectories without launching SMP. It uses the renderer’s `--stage-events` option. For each case the renderer copies only `events.db` to a temporary directory beside the output, checks its SHA-256 against the raw source identity and points the SQLite reader at that copy. The reader's shared-memory and journal files stay off the archive. This mode requires a standalone database with no nonempty WAL or rollback journal. If one is present, obtain a consistent snapshot from the producing workflow and keep the original journal with its database. The output directory and its sibling `derived` must be outside the input workspace.

## Render directly

The main-paper entry point draws the network, realized-activity and state-index comparison:

```bash
python -m experiments.paper.mechanisms.pathway_formation.plot_baseline \
  --workspace RAWROOT \
  --output OUTPUTDIR --stage-events
```

`RAWROOT` contains the two finished saved-run directories listed below. The command reads their original opinions, event databases, follow graphs and metadata, recomputes the adopted indices and native-step activities, and generates the figure. Paper artifacts, CSVs, verification previews and prior analysis caches are not rendering inputs. Keep the generated `OUTPUTDIR` separate from the raw-run directories.

With no path arguments, input resolves through the `local_mech` workspace in the workspace manifest (`SIMULATION_WS_PATH`, default `sim_ws.json`); output is the registered `EHK_PATHWAY_FORMATION_OUTPUT_DIR` plus `figures`, default `outputs/experiments/paper/mechanisms/pathway_formation/figures/`.

The output directory contains:

- `mech_map_baseline_cmp.pdf`;
- `mech_map_baseline_cmp.png`;
- `mech_map_baseline_cmp_caption.tex`, a caption fragment exported by the same producer;
- `provenance.json`, describing the input records and numerical/rendering protocol.

### Code ownership

- `figure1_design.py` fixes the two simulation cases, seeds and requested snapshot times.
- `baseline_data.py` measures state-index histories and builds the frozen force-layout inputs. Its `Snapshot` and `CaseData` types are independent of the command-line entry point.
- `ehk.micro.activity` measures native-step `R,V` from a saved simulation. This reusable reader owns event replay and saved-graph checks; it has no figure dependencies.
- `baseline_display.py` owns Figure 1's positive-observation smoothing and mass-aligned drawing coordinates. These are display transforms, separate from the raw activity measurements.
- `render_baseline.py` draws the single publication layout and exports its caption and display protocol. `figure_style()` confines the style to a Matplotlib context, so drawing or saving Figure 1 does not change another figure's defaults.
- `plot_baseline.py` validates inputs, calls these modules, stores derived documents and exports the figure and provenance. It uses the shared `source_hashes` and atomic `save_figure` helpers, retaining the original physical size and export DPI.

The renderer returns `(figure, display_protocol)` through `render_with_protocol`; there is no second rendering wrapper. Supplementary landscapes retain their separate entry point below.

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

The run command uses `FIGURE1_CASES` and `figure1_tasks()` in `figure1_design.py`, independent of the other mechanism scenarios. Omitting `--smp-binary` uses the registered `SMP_BINARY_PATH`. The shared simulation runner records its frozen `plan.json`, executable/source binding and task journal under `RAWROOT/.paper-runtime/figure1/`. An existing matching completed run can be reused; metadata with different parameters or seeds is rejected. This generation command is separate from plotting: `plot_baseline` never launches or resumes a simulation.

### Read-only rendering and output records

Plotting calls `SimulationAdapter.validate_existing()` to check the fixed metadata and seeds, then checks the record's finished/sanitized status and opens it with `RawSimulationRecord`. It does not call `SimulationAdapter.is_cached()`, which is a simulation-runner check requiring a newer storage-ready receipt and can reject complete older records. The renderer needs readable finished raw data, not a new SMP execution or storage-sealing operation.

`source_identity()` authenticates each run before and after measurements. Changed source content aborts rendering. Opinion trajectory chunks are also checked by the SDK reader. Rewiring measurement uses SELECT queries and in-memory graph replay only. Every stored graph is compared with the replayed topology, blocked existing-target attempts are excluded, and per-agent out-degrees must remain unchanged. Direct rendering without `--stage-events` allows SQLite to create reader sidecars next to the database. Use it on a private working copy.

The generated SQLite archive is `OUTPUTDIR/../derived/analysis.sqlite`. The command writes the measured case documents to `figure1.cases`, the complete raw `R` and `V` arrays to `figure1.activities`, and their source/protocol binding to `figure1.protocol`, using the same case keys. These are derived outputs, not a required input cache. Raw activity arrays retain zero observations and their native update positions even though the publication display omits zeros and values below its plotting range. Provenance records source identities, implementation hashes, package versions, panel mapping, mass-alignment diagnostics, smoothing/marker rules and output hashes.

### Time and index calculation

The normalized time is `t_n = t / t_a`. The active time `t_a` is recomputed using the existing activity definition with `active_threshold=0.98` and `min_inactive_value=0.75`; it differs from the stored terminal step `T`.

| Pathway | Verified `t_a` | Verified `T` | `T / t_a` |
| --- | --- | --- | --- |
| PbS | 679 | 870 | approximately 1.281 |
| SbP | 1962 | 3104 | approximately 1.582 |

The four network snapshots use `t_n = 0.1, 0.25, 0.5, 1`, mapped to `floor(t_n * t_a)` and measured directly at those integer steps. Thus the last network snapshot is at `t_a`, rather than at `T`. The requested normalized times and realized integer steps are distinguished in provenance.

The state-index panels retain the complete `[0,T]` history on a common normalized-time axis extending to 1.6. Each state-index curve stops at its own `T/t_a`. Their snapshot markers are evaluated directly from the saved states rather than interpolated from neighboring samples. The activity panels instead use the original update-start clock described below.

The state indices use the shared `MeasurementEvaluator`: the adopted clustered-reference complement for `I_p` and `I_s`, current edge-endpoint/user-weighted `I_h`, and the formal 4081-node binned KDE protocol. `I_w` uses the canonical adaptive trajectory samples over `[0,T]`, its chronological signed trapezoidal integral, and the endpoint completion `(1-I_p(T))*I_h(T)`. Adding the displayed snapshot measurements does not redefine the canonical integral. The verification values are approximately `I_w=0.417` for PbS and `I_w=0.930` for SbP.

### Native-step activities and displayed markers

For the update `t -> t+1`, the raw measurements are

\[
R(t)=\frac{B(t)}{n},\qquad
V(t)=\frac{1}{n}\sum_i|x_i(t+1)-x_i(t)|,
\]

where `B(t)` counts successfully completed tie replacements. Event-log step `s` denotes the completed transition `s-1 -> s`, so the activity-array position is `t=s-1`. PbS has 870 update samples and SbP 3104. The reader does not estimate activities from state-index derivatives or from the number of unverified rewiring log entries.

The activity panels use a base-10 symlog raw-time axis with `linthresh=1` and `linscale=.2`, shortening the linear 0--1 interval. Their ordinate is logarithmic with a lower display limit of `1e-6`; this display limit does not remove values from the raw arrays. Zero observations are omitted from the plotted lines.

Each quantity has its own first-zero time. Before that first zero, the positive measured values form a dark solid line. Afterwards, the renderer evaluates the arithmetic mean of positive observations in the inclusive original-time window `[t-15,t+15]` at each retained positive time `t`. This is a 31-step raw-time window, not a window of 31 reindexed positive events. The resulting conditional-positive tail is a pale solid line: its RGB color is mixed with 45% white. The tail is not dashed. The mean excludes zero-activity rounds; it therefore describes positive-activity amplitudes rather than their unconditional time average. Neither times nor values are extrapolated beyond positive-time support.

Vertical guides and numbers 1--4 identify the same four snapshot times in both activity and state-index panels. Hollow activity markers are points on the displayed lines. At an exact plotted time they use that displayed sample; at a removed zero time within the smoothed tail they interpolate along the displayed polyline, linearly in transformed symlog x and logarithmic y. A hollow activity marker therefore need not equal the raw activity at that update. Markers below `1e-6` or outside positive-time support are omitted. State-index and phase-plane markers have a different role: they are direct measurements of the saved snapshot states, without display-curve interpolation.

### Figure geometry and deterministic network layout

The panel mapping, from left to right, is:

| Panels | Content |
| --- | --- |
| `(a1)`--`(a4)` | PbS network snapshots |
| `(b1)`--`(b4)` | SbP network snapshots |
| `(c,d)` | PbS and SbP realized activities `R,V` on raw time |
| `(e,f)` | PbS and SbP state-index histories on normalized time |
| `(g)` | Shared `I_p`--`I_h` paths with all eight snapshot states |

The shared horizontal opinion colorbar is below the networks. A single bottom row gives the requested column values `t_n=.1,.25,.5,1` for both network rows. The upper activity and state-index panels hide their x tick labels; the lower panels supply their respective time scales. The state-index panels omit the generic `Index` ylabel and identify the three quantities in the legend. `I_w`, the actual activity/terminal times and display conventions are stated in the exported caption.

The PDF is authored at `0.95` of the manuscript text width for the current letter-paper, 2 cm margin template: 6.578937 by 2.8 inches (approximately 167.105 by 71.12 mm). It is intended for `width=0.95\textwidth` without cropping. The font family is serif with Computer Modern mathematics: base/axis labels 7.1 pt, network labels 7.2 pt, panel letters 8 pt and ticks about 6--6.3 pt. The exported figure already has its final physical size.

Every network snapshot retains all 500 nodes and every directed follow tie. Arrowheads are omitted for readability; each rendered line still represents an actual directed tie. Node color shows the current opinion on the same fixed `[-1,1]` scale. No nodes or edges are removed to make the layouts appear segregated.

The rendering environment requires Python >=3.11 and NetworkX >=3.5. The force layout remains `networkx.spring_layout` with explicit `method="force"`, seed `42`, sorted node and edge insertion order, and a fixed warm-start sequence. Positions advance through the frozen normalized-time sequence `[0, .1, .15, .25, .5, .6, 1]`; only the four final-design times are displayed. The intermediate states preserve the selected design's position protocol. The initial graph receives 50 iterations and later states 200 iterations, with threshold `1e-4`, scale 1 and center `(0,0)`.

Each displayed force layout is then rotated independently about the unweighted positional centroid `c=mean_i p_i`. Drawing masses are `m_i=1-x_i`; the mass first moment `q=sum_i m_i(p_i-c)` is rotated vertically downward. This gives zero gravitational torque and positive potential-energy curvature for a nonzero moment. A zero-moment layout uses a deterministic positional principal axis as a neutral fallback; coincident points are rejected because they have no nonzero height to normalize. These drawing weights do not change model opinions or dynamics.

An isotropic scale gives each rotated snapshot a common displayed vertical span of 2. The two states in each upper/lower column share the required horizontal extent; column widths and center spacing can differ across columns. This packs narrower late-stage layouts more tightly while keeping the upper and lower snapshots aligned. No anisotropic stretching is applied. Rotation, isotropic scale, physical column geometry, exact force chronology, package versions and input identities are recorded in provenance. Node positions remain drawing coordinates, not additional model state.


Supplementary landscapes belong to [force_landscape](../force_landscape/README.md); the complete Figure 4 belongs to [natural_evolution](../../reposting/natural_evolution/FIGURE4.md).
