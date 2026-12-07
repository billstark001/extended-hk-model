# Network organization and closure comparison

This study owns pathway-conditioned rewiring, rewiring-time and closed-triad summaries, Figure 5, and the Random/StructureM9 closure comparison. It reads the adopted versioned statistics; pathway tendency is descriptive, not a treatment-selection rule.

The full [main-scan figure guide](../../main_scan/README.md) retains the authenticated database/origin selections, history scope and primary-statistics cleanup record. Main heatmaps and complete trajectories belong to `main_scan`; Figure 4 belongs to [natural repost evolution](../../reposting/natural_evolution/README.md).

## Figure 5 and grouped summaries

The current Figure 5 entry is `formation_features`. It needs only this model
checkout, its installed dependencies and the versioned statistics databases;
it does not read a paper checkout, manuscript CSV exports or preview artifacts.

```sh
python -m experiments.paper.mechanisms.network_structure.formation_features \
  --database /data/data1/stats-v3.sqlite --database /data/primary/stats-v3.sqlite \
  --origin original-data1 --origin original-data2 --origin original-data3 \
  --cutoff .6 --output /external/formation-features
```

The CLI validates measurement protocols and raw-run identities before pooling.
Panels a–c use both algorithms at history 0 and retain rewiring count, absolute
mean event step and activity-normalized mean event step. Panel d uses runs with
at least two recorded terminal KDE opinion peaks, at Structure history 0 and
Opinion history 0/2/6. It computes the first saved upcrossing of `I_s=.8` directly
from `x_indices/g_index`, with linear interpolation between adjacent samples.
Initial attainment is at the initial step. Unreached runs retain missing times,
are counted explicitly and are not assigned the recorded terminal step.

Panel d shows equal-run arithmetic means and population SD among observed
attainers, in raw steps on a symlog axis. The displayed SD lower extent is
clipped at zero; exported SD is unchanged. It no longer computes or plots the
old local-homogeneity AUC panel. Panel e combines both pathway groups' terminal
closed-triad means/SD; the last slot contains the legend. Across a–e, PbS uses
dashed lines/open circles and SbP uses solid lines/filled circles. Opinion
history 0/2/6 uses orange/green/purple, respectively, with identical markers.

The layout uses a compact 11.4-by-5.25-inch canvas, reduced row padding and a
legend inside the final subplot slot. Font sizes and complete displayed SD
extents are retained; panel d uses the shorter axis label `Time to I_s=0.8`.

Outputs are `figures/grad_index_interpret.{pdf,png}`, `feature_summary.csv`,
`first_attainment_summary.csv`, `first_attainment_runs.csv.gz`,
`figure5_points.csv`, and `figure5_sources.json`. The receipt records input
hashes, measurement identities, denominator/attainment counts and renderer plus
shared first-attainment source identities. No simulations or raw-state index
calculations are started.

The following commands retain **historical grouped-bar and cutoff diagnostics**,
not the current Figure 5 panel layout:

```sh
python -m experiments.paper.mechanisms.network_structure.plot --help
python -m experiments.paper.mechanisms.network_structure.plot_raw --help
python -m experiments.paper.mechanisms.network_structure.grouped_summary --help
python -m experiments.paper.mechanisms.network_structure.cutoff_audit --help
```

Supply explicit `--database`, `--origin`, `--analysis-id`, `--history-scope` and `--output` selections. Grouped figures also need the declared `--cutoff`. `original-design` retains StructureM9 at history 0 and OpinionM9 at history 0/2/6; `zero` is a separate matched-history descriptive subset. These commands start no simulations.

## Closure comparison

```sh
python -m experiments.paper.run closure_comparison --plan-only
python -m experiments.paper.run closure_comparison_kh0 --plan-only
python -m experiments.paper.run closure_comparison --run-dir /path/to/new/closure --smp-binary /path/to/smp --freeze-only
python -m experiments.paper.run closure_comparison --run-dir /path/to/new/closure --smp-binary /path/to/smp --concurrency 4
python -m experiments.paper.analyze replicate --raw-root /path/to/new/closure --metadata-source record --origin closure-seeded --database /path/to/closure-stats.sqlite
python -m experiments.paper.mechanisms.network_structure.closure_comparison --help
```

The primary design compares Random and StructureM9 at `N=500`, expected out-degree 15, `alpha=q=.05`, `p=.1`, `epsilon=.45`, ten recommendations, history 3, 100 repeats and at most 20,000 steps. The `closure_comparison_kh0` profile repeats that comparison at history 0; analyze it with `replicate --design closure_comparison_kh0` and a distinct origin/output.

The reporting CLI reads the selected `replicate` statistics once and exports both figures and
`tables/closure_comparison.tex`. The table contains only a booktabs `tabular`; the manuscript
owns its caption, label and table environment. Rows are grouped by recorded retained-post count
and algorithm. The four measurements are pathway index, terminal community count, terminal
opinion-peak count and closed triads, each reported as mean ± population SD (`ddof=0`). `At limit`
counts runs observed through 20,000 steps. Missing history, measurements or step counts remain
unavailable (`--`); no missing value is replaced with zero and no seed-pairing claim is inferred.

```sh
python -m experiments.paper.mechanisms.network_structure.closure_comparison \
  --database /path/to/closure-stats.sqlite --origin closure-seeded \
  --analysis-id ANALYSIS_ID --output /path/to/report
python -m experiments.paper.mechanisms.network_structure.closure_comparison \
  --database /path/to/closure-stats.sqlite --database /path/to/closure-kh0-stats.sqlite \
  --origin closure-seeded --origin closure-kh0-seeded \
  --analysis-id ANALYSIS_ID --analysis-id KH0_ANALYSIS_ID \
  --output /path/to/report --table-only
```

`--table-only` skips figures. With one history, the `figures/replicate_zignani`
basename has no history suffix. A multi-history selection renders separate figures with `_kh0`, `_kh3`,
etc. suffixes (`_khunavailable` for missing history), rather than pooling histories.
`summarize_statistics(rows)` exposes the grouped calculations; `table_rows(summaries)` and
`TABLE_HEADERS` provide the study's cells to `common.io.latex.write_tabular`. All numeric
formatting, escaping and atomic tabular writing belong to that shared module.

The frozen 2026-12-01 comparison can be exported from its actual two statistics databases:

```sh
python -m experiments.paper.mechanisms.network_structure.closure_comparison \
  --database /Volumes/Cache/ResearchData/ehk/supplement/20261201-v1/closure_comparison/statistics/stats-v3.sqlite \
  --database /Volumes/Cache/ResearchData/ehk/supplement/20261201-v1/closure_comparison_kh0/statistics/stats-v3.sqlite \
  --origin closure_comparison-seeded --origin closure_comparison_kh0-seeded \
  --analysis-id c02a972764f1482777cbdc52e4e774543333c5de43ee77559efe383c40d50e8e \
  --output /path/to/report --table-only
```

New runs derive treatment-independent initial-network and opinion seeds within each repeat. This is a prescribed matched-initialization design; preserve actual step-zero states when authenticating an executed pair. Existing unseeded or previously independently seeded records retain their original provenance. The historical saved statistics mode remains `replicate`; the generating CLI is `closure_comparison`.

Report degree, triads and communities separately from opinion peaks. The corrected recommendation-tie rule requires a new dataset and executable binding. A small old/corrected-build comparison can audit whether network conclusions need broader reruns; it is not provided as a new automatic profile by this migration.
