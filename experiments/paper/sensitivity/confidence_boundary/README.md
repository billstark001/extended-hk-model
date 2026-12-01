# Confidence-boundary selection

The primary `confidence_boundary` profile has 100 repeats at each epsilon in `.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.7,.8,.9,1` (1,600 runs). It uses Random recommendation, `N=500`, expected out-degree 15, `alpha=q=.05`, `p=.1`, ten recommendation slots, history 3 and at most 20,000 steps. New seeded repeats share initial-network/opinion seed identities across epsilon values; historical data do not gain retrospective pairing.

`confidence_boundary_kh0_local` is the implemented local check: epsilon `.35,.45,.55`, history 0, 100 repeats (300 runs), sharing the corresponding new primary repeat seed identities. It is not a full epsilon/history factorial.

```sh
python -m experiments.paper.run confidence_boundary --plan-only
python -m experiments.paper.run confidence_boundary_kh0_local --plan-only
python -m experiments.paper.run confidence_boundary --run-dir /path/to/new/epsilon --smp-binary /path/to/smp --freeze-only
python -m experiments.paper.run confidence_boundary --run-dir /path/to/new/epsilon --smp-binary /path/to/smp --concurrency 4
python -m experiments.paper.analyze epsilon --raw-root /path/to/new/epsilon --metadata-source record --origin epsilon-seeded --database /path/to/epsilon-stats.sqlite
python -m experiments.paper.sensitivity.confidence_boundary.plot --database /path/to/epsilon-stats.sqlite --origin epsilon-seeded --output /path/to/epsilon-figures
```

For the local check use analysis mode `epsilon --design confidence_boundary_kh0_local`, its actual raw root, a distinct origin and separate figures. `epsilon` remains the saved-statistics mode; it is not a simulation-command alias. The plot reports I_w, Leiden community count and opinion peak count. Peak distance 50 is the primary new analysis setting; distance 20 is an explicit measurement sensitivity, not a silent replacement of saved values. Analysis records the Leiden seed and peak protocol.

See [reproduction](../../../../docs/paper-reproduction.md) for source identities and the distinction between parameter selection and numerical validation.
