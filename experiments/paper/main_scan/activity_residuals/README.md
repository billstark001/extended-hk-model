# Historical initial-activity residuals

These entries reproduce the bounded data1 analysis from its authenticated
statistics and optionally check archived first-step observations. They do not
read the manuscript checkout. All inputs and outputs are explicit.

```sh
export PYTHONPATH="src:/path/to/social-media-models"
.venv/bin/python -B -m experiments.paper.main_scan.activity_residuals.analyze \
  --database /data/data1/stats-v3.sqlite --output /data/data1-residuals
.venv/bin/python -B -m experiments.paper.main_scan.activity_residuals.plot \
  --source /data/data1-residuals/data1_analysis_manifest.json \
  --output /data/data1-residual-figures
```

The reader requires the recorded data1 SHA-256
`fc091b7cb7ff3f022bbe5d3fa51cd33739c42ce757b4f728f2f1f8da354a9236`,
the two recorded analysis identities and their common measurement contract.
It reads 12,288 run scalars through immutable/read-only/query-only SQLite,
rejects nonempty WALs and checks DB/sidecar hashes and metadata before/after.
It does not decode trajectories or cache per-run statistics. Other batches
belong to the general [`figure3`](../README.md) workflow.

The six scopes preserve the original history/repost mixture or compare both
policies at kh0, separately by repost probability. Bootstrap sampling preserves
observed stratum weights and treats algorithms independently. Boundaries
require a unique upward crossing in log(q), with no extrapolation or monotonic
fit. Unestimable draws retain their status; reported percentile intervals are
conditional on estimability. Endpoint groups are descriptive, post-treatment
subsets. This analysis uses Iw, not an unrecorded P/E event order.

Frozen default coefficients match the original 256-initialization calibration
from [`initial_activity.run`](../initial_activity/README.md). The explicit
`--prediction-dex`, `--analytic-prediction-dex`, `--alpha-match-factor` and
`--q-match-factor` options support a different calibration; the receipt records
the actual values. Simultaneously matched R and V use adjacent valid
log-alpha/log-q boundary interpolation, not new controlled simulations. Neither
calibration uncertainty nor interpolation-model uncertainty enters the intervals.

The renderer authenticates every input table against its source receipt and
resolves references relative to that receipt, including after relocation. New
receipts use owner-relative POSIX paths and repository-relative source hashes;
frozen v1 receipts remain readable through the explicit legacy path-map service.

## Optional read-only historical check

```sh
.venv/bin/python -B -m experiments.paper.main_scan.activity_residuals.historical \
  --root /data/pathway-index-scan --stats /data/data1/stats-v3.sqlite \
  --calibration /data/initial-default/summary.csv --output /data/historical-initial
```

This requires the actual data1/data2/data3 `run/` archives. The default kh0/p0,
alpha=q=.05 cohort reads only the opinion/count prefix, the initial graph and
first-step rewiring events. It replays successful edge changes in RAM and
records initial hashes, without assigning missing historical seeds. Historical
m is V/alpha and cannot independently validate V. Two data1 Iw benchmarks also
use the canonical metric-6 evaluator, full opinions and lazy RAM graphs; use
`--skip-iw-benchmark` to omit these, in which case `--stats` is optional.
`--calibration` is optional and compares an explicit external native summary.
No graph cache or source sidecar is written. Missing archives fail rather than
silently selecting another source.
