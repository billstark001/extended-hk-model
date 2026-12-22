# Initial activity from ER networks and uniform opinions

This package owns the analytical approximation, original-Go first-step collector, 12-panel comparison and three-panel alpha/q contours. It requires no manuscript checkout, figure PDF or archived calibration. All generated data and receipts belong in an explicit output directory outside source.

The [current six-panel Figure 3](../README.md#current-figure-3-six-heatmaps) reads saved statistics with `main_scan.plot` and needs no calibration. The [early-plateau analysis](../activity_platform/README.md) measures realized activity over multiple rounds.

For the historical seven-panel Figure 3, the following example generates the one-step calibration and renders the data1 subset. Run from the model root with the SMP Python bindings available.

```sh
export PYTHONPATH="src:/path/to/social-media-models"
.venv/bin/python -B -m experiments.paper.main_scan.initial_activity.run \
  --micro-source /path/to/social-media-models --design default \
  --repeats 256 --concurrency 4 --output /data/initial-default
.venv/bin/python -B -m experiments.paper.main_scan.figure3 \
  --database /data/data1/stats-v3.sqlite --origin original-data1 \
  --calibration /data/initial-default/summary.csv --output /data/figure3-historical-data1
```

`--design default` generates the eight h/m/R/V rows for [historical panel g](../README.md#historical-figure-3-seven-panels). Omitting `--design` selects `sweep`, which evaluates 48 plotting configurations (47 unique parameter cells) covering confidence radius at three exposure budgets, q/alpha at three geometric rate scales and k_N/k_R at three total budgets. The fixed 256 seed pairs start at `(20261205, 1844712)` and are reused across policies and cells. Fewer repeats provide a bounded smoke test.

Execution uses `--concurrency N` (default 4), following the repository's [concurrency policy](../../../../docs/concurrency.md). It limits simultaneous native collector processes; native thread settings remain separate. The retired `--workers` spelling is rejected.

```sh
.venv/bin/python -B -m experiments.paper.main_scan.initial_activity.run \
  --micro-source /path/to/social-media-models --repeats 256 --output /data/initial-sweep
.venv/bin/python -B -m experiments.paper.main_scan.initial_activity.plot \
  --input /data/initial-sweep/summary.csv --output-dir /data/initial-figures
.venv/bin/python -B -m experiments.paper.main_scan.initial_activity.rate_plane \
  --output /data/initial-plane/initial_activity_alpha_q
```

The comparison renderer requires the full sweep; a default-only calibration is deliberately insufficient for its 12 panels. The rate-plane renderer uses analytical coefficients only, with epsilon=.45, k_N=15, k_R=10 and alpha/q in [.005,1]. No dense grid is saved.

The native adapter calls the actual SMP ER generator, recommendation factories, HK dynamics and edge updates. N=500, noise=.1, mix=.1, kh=0, p=0. It measures h from initial eligible exposure and m from concordant-post means, independently of measured R and V. Completed edge changes are checked against the native update count. `V=alpha*m` is an update identity; `E[R]=q*h` is a conditional expectation, not a per-run equality. Uncertainty uses independent initialization means, never individual agents as replicates. Same initial hashes are checked across policies. Only seeds and scalar records are persisted; no graph, full opinion array, exposure list or trajectory is written.

`analytic.py` uses a Poisson degree approximation, point-ranked Opinion slots and a folded-normal mean displacement, integrated over Uniform[-1,1] with boundary correction. It is unfitted. Low epsilon and small budgets can produce large approximation errors; the sweep reports those discrepancies. M9 slot rounding is `floor(.1*k_R+.5)`, matching Go.

The Go module has no checkout-relative replacement. `--micro-source` supplies the dependency at build time; generated modules and binaries use a temporary directory. The source manifests and executable hash identify the actual build. Receipts use `path_base: manifest-directory`, owner-relative POSIX locations and repository-relative source hashes. Completed calibration receipts are not overwritten. CLI relative inputs are relative to invocation; persisted references are relative to their receipt, using `common.io.references` for relocation.
