# Network organization and closure comparison

This study owns pathway-conditioned rewiring, rewiring-time and closed-triad summaries, Figure 5, and the Random/StructureM9 closure comparison. It reads the adopted versioned statistics; pathway tendency is descriptive, not a treatment-selection rule.

The full [main-scan figure guide](../../main_scan/README.md) retains the authenticated database/origin selections, history scope and primary-statistics cleanup record. Main heatmaps and complete trajectories belong to `main_scan`; Figure 4 belongs to [natural repost evolution](../../reposting/natural_evolution/README.md).

## Figure 5 and grouped summaries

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
`tables/t_closure_comparison.tex`. The table contains only a booktabs `tabular`; the manuscript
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

`--table-only` skips figures. With one history, the original `figures/f_replicate_zignani`
basename is preserved. A multi-history selection renders separate figures with `_kh0`, `_kh3`,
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
