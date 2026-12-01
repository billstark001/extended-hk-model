# Force landscapes and frozen-state drift probe

This study uses the counterfactual probe implemented by `social-media-models`. Go reads archived runs and reconstructs the selected states directly. Tasks use the shared `TaskRegistry`, frozen plans, execution and timing journals; `--scenario all` selects the eleven saved-record cases.

See [`RESULTS.md`](RESULTS.md) for the completed run's numerical summary.

The default run covers the 11 archived mechanism records: baseline, PbS, SbP, influence, retweet, opinion recommendation, and phases 1--5. These retain the inputs for the historical mechanism-map analysis and the independent supplementary landscapes. The main-paper `plot_baseline` figure now uses a separate pair of reproducible `p=0.1` examples; it does not use these probe estimates.

The active steps come from the paper's existing definition (`active_threshold=0.98`, `min_inactive_value=0.75`). Each record is evaluated at `t_n = 0.0, 0.1, ..., 1.0`, mapped to the nearest integer simulation step. Both requested and realized normalized times are stored.

This is an 11-point frozen-state counterfactual analysis. It is intentionally different from the old plot's ten time-window KDE estimates (`[0,.1), ... ,[.9,1]`): every new curve asks what force a hypothetical opinion would experience at one exact frozen network/feed state.

## Run

Build the probe binary and make the local bindings importable:

``` bash
cd ../social-media-models
make build-probe
pip install -e .

cd ../extended-hk-model
python -m experiments.paper.mechanisms.force_landscape.run
```

Existing `EHK_SOCIAL_FORCE_INPUT_DIR` and `EHK_SOCIAL_FORCE_OUTPUT_DIR` settings remain supported. The default input directory is `outputs/experiments/paper/mechanisms/pathway_formation/raw`. Set `EHK_SOCIAL_FORCE_INPUT_DIR` in `.env` or use `--workspace` when the records live elsewhere.

`SMP_PROBE_BINARY` configures the same probe executable used for paper pathway statistics. Archived directories without `metadata.json` receive their explicit scenario metadata in the probe request; the source files remain unchanged.

Defaults:

- opinion grid: `[-1, 1]` with step `0.01` (201 points);
- 20 recommendation replicates per anchor agent;
- all 500 agents as anchors;
- a fixed common probe RNG for every scenario.

The fixed common RNG makes the run reproducible and reduces Monte Carlo noise in cross-scenario comparisons. Probe randomness is isolated from simulation randomness.

Useful overrides:

``` bash
python -m experiments.paper.mechanisms.force_landscape.run \
  --scenario pbs \
  --replicates 40 \
  --grid-step 0.01 \
  --probe-binary ../social-media-models/smp-probe
```

## Outputs

`outputs/experiments/paper/mechanisms/force_landscape/` contains:

- `counterfactual_probe_<scenario>.npz` for all 11 mechanism records;
- `manifest.json`;
- `runtime/attempt-*/plan.json`, completion events and status;
- `figures/counterfactual_probe_landscape.png`;
- `figures/counterfactual_probe_landscape.pdf`.

Each NPZ stores total, neighbor, and recommendation force means/variances, concordant counts, sample/activity counts, and the integrated zero-mean potential. The Go evaluator's `f_probe` is the actual expected one-step drift and therefore already includes HK `Influence` (`alpha`). The paper's existing NOD landscape removes that update-rate coefficient. Both scales are stored:

- `f_probe_*` and `drift_potential`: actual one-step drift scale;
- `social_force_* = f_probe_* / alpha` and `potential`: the paper-comparable coefficient-free scale used by the generated figure.

The displayed potential follows

```
F_CF(x, t_n) = f_probe(x, t_n) / alpha
V_CF(x, t_n) = - integral F_CF(x, t_n) dx.
```

## Supplementary mechanism-map landscape selection

`experiments.paper.mechanisms.force_landscape.plot_supplement` accepts `--landscape {observational,probe}`. This option changes only the potential estimator: its NOD/FOD panels continue to show the original trajectories of all agents. Probe mode uses the total counterfactual force for NOD potential and its neighbor component for FOD potential.

To redraw the supplementary mechanism maps with probe potentials:

``` bash
python -m experiments.paper.mechanisms.force_landscape.plot_supplement \
  --landscape probe
```

The outputs write the supplementary PDF/PNG pairs under `EHK_FORCE_LANDSCAPE_OUTPUT_DIR/figures`, default `outputs/experiments/paper/mechanisms/force_landscape/figures/`. Omit `--landscape probe` (or select `observational`) to use the observational time-window KDE potentials.

The main-paper network-and-index figure is generated independently:

```bash
python -m experiments.paper.mechanisms.pathway_formation.plot_baseline \
  --workspace RAWROOT \
  --output OUTPUTDIR
```

That command recomputes the two selected runs from raw records and writes `f_mech_map_baseline_cmp.pdf`, `f_mech_map_baseline_cmp.png` and `provenance.json`. It has no `--version` or `--landscape` option. See the [mechanism-case figure documentation](../pathway_formation/FIGURE1.md) for inputs, simulation seeds, time normalization and deterministic layout.

To draw a standalone comparison from saved NPZ files without rerunning the probe:

``` bash
python -m experiments.paper.mechanisms.force_landscape.plot \
  outputs/experiments/paper/mechanisms/force_landscape/counterfactual_probe_pbs.npz \
  outputs/experiments/paper/mechanisms/force_landscape/counterfactual_probe_sbp.npz
```

The landscape programs are separated by scientific role:

- `experiments.paper.mechanisms.pathway_formation.plot_baseline`: main-paper network snapshots, state-index trajectories and observed pathway comparison;
- `experiments.paper.mechanisms.force_landscape.plot_supplement`: supplementary observational KDE or counterfactual-probe landscapes;
- `theory.force_landscape.plot`: analytic ideal-state landscapes.

Figure 1 uses the pathway-formation output; supplementary landscapes use the force-landscape output. The analytic figure goes to `outputs/theory/force_landscape/figures/`.
