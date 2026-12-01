# Fixed-time and state-triggered switching

This package owns the implemented `staged_timing` design, execution, analysis and plot entry. It uses 432 groups: the staged study's nine core `(alpha,q)` cells times `p=0,.1,.25` times 16 repeats, with an independent initialization namespace. Core parameters are `N=500`, expected out-degree 15, `epsilon=.45`, history 0, ten recommendation slots and horizon 2048.

Four arms retain OpinionM9, use StructureM9 throughout, switch at step 128 for 512 steps, or switch at the first excess-concordance crossing of .10 (latest step 1536) for 512 steps. Temporary switches restore OpinionM9 afterward. The primary contrast is state minus fixed endpoint separation, with lower values preferred.

Timing requires completed corrected-rule core staged evidence. The gate compares late minus early 512-step switching effects among references with both stages, requires absolute mean at least .05, and requires the 95% t interval to exclude zero. Epsilon/history sensitivities do not enter that gate. A gate from unrecorded/old ranked ties cannot release corrected timing.

```sh
python -m experiments.paper.run staged_timing --plan-only
python -m experiments.paper.run staged_timing --workspace WORKSPACE --smp-binary /path/to/smp --stage-evidence /path/to/corrected/staged --concurrency 6
python -m experiments.paper.interventions.timing.plot /path/to/staged_timing --tables-only
python -m tools.paper_records.bundle export --dataset /path/to/staged_timing --output /path/to/timing-bundle --require-complete
```

See [staged switching](../staged_switching/README.md), [paired datasets](../../../../docs/paired-datasets.md) and [reproduction](../../../../docs/paper-reproduction.md) for measurement, immutable provenance and raw-root relocation. Missing stages and incomplete pairs remain visible; no outcome-based completion filtering is introduced.
