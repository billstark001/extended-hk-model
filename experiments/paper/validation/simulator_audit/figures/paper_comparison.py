"""Two-version supplement figure from the frozen March/current audit records."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from common.io.json import atomic_json, sha
from common.io.references import portable_path, resolve_path
from common.numerics.kde import get_kde_pdf
from common.plotting import setup_paper_params
from common.statistics import student_t_mean_interval
from common.storage.tables import RowTables
from ehk.metrics.polarization import opinion_peak_count

VERSIONS = ('march', 'current')
SETTINGS = ('st0', 'op0', 'op2', 'op6')
METRICS = ('iw', 'ip', 'ih', 'is_index', 'triads', 'rewires', 'indegree_std', 'opinion_variance')
KEYS = ['alpha', 'q', 'p', 'setting']
CASE = dict(alpha=.01, q=.1, p=.5, setting='op6', replicate=4)
STEM = 'simulator_version_comparison'


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _select(frame, keys):
    return frame[np.logical_and.reduce([frame[k] == v for k, v in keys.items()])]


def _estimate(values):
    return asdict(student_t_mean_interval(np.asarray(values, dtype=float)))


def _table(output, name, frame):
    frame.to_csv(output/(name+'.csv'), index=False, lineterminator='\n')


def _read(dataset, case_review):
    verified, study = _json(dataset/'verification.json'), _json(dataset/'study.json')
    if verified.get('state') != 'complete' or verified.get('scope') != 'full':
        raise ValueError('the completed full study is required')
    if sha(dataset/'analysis.sqlite') != verified['analysis_sha256']:
        raise ValueError('changed source analysis database')
    with RowTables(dataset/'analysis.sqlite', readonly=True) as database:
        runs = pd.DataFrame(database.rows('runs'))
        curves = pd.read_sql_query('SELECT * FROM trajectories WHERE alpha=? AND q=? AND p=? '
                                   'AND setting=? AND replicate=? AND build IN (?,?)',
                                   database.connection, params=(*CASE.values(), *VERSIONS))
    runs = runs[runs.build.isin(VERSIONS)].copy()
    expected = {(task['id'], build) for task in study['tasks'] for build in VERSIONS}
    if len(runs) != 1536 or runs.duplicated(['task', 'build']).any() or set(zip(runs.task, runs.build)) != expected:
        raise ValueError('expected 768 complete March/current pairs')
    if runs.groupby('task').initial_physical_sha256.nunique().max() != 1:
        raise ValueError('different physical initial states in a pair')
    receipt = _json(case_review/'verification.json')
    if receipt['analysis_sha256'] != verified['analysis_sha256']:
        raise ValueError('the reviewed case belongs to another dataset')
    if sha(case_review/'summary.sqlite') != receipt['outputs']['summary.sqlite']:
        raise ValueError('changed reviewed endpoint opinions')
    with RowTables(case_review/'summary.sqlite', readonly=True) as database:
        opinions = pd.DataFrame(database.rows('endpoint_opinions'))
    opinions = opinions[(opinions.replicate == CASE['replicate']) & opinions.build.isin(VERSIONS)].copy()
    if opinions.groupby('build').size().to_dict() != {'march': 500, 'current': 500}:
        raise ValueError('incomplete selected-case endpoint opinions')
    for build in VERSIONS:
        row = _select(runs[runs.build == build], CASE).iloc[0]
        curve = curves[curves.build == build].sort_values('step')
        if curve.step.iloc[0] != 0 or curve.step.iloc[-1] != row.stop_step or curve.ip.iloc[-1] != row.ip:
            raise ValueError('selected trajectory has an incorrect endpoint')
        if opinion_peak_count(opinions[opinions.build == build].opinion.to_numpy()) != row.opinion_peak_count:
            raise ValueError('reviewed opinions disagree with the canonical peak count')
    return runs, curves, opinions, verified, study, receipt


def _summaries(runs):
    cells = runs.groupby(['build', *KEYS])[list(METRICS)].mean().reset_index()
    composition = runs.groupby(['build', *KEYS]).agg(
        n=('task', 'size'), single=('opinion_peak_count', lambda v: int((v == 1).sum())),
        double=('opinion_peak_count', lambda v: int((v == 2).sum())),
        triple=('opinion_peak_count', lambda v: int((v == 3).sum()))).reset_index()
    cells = cells.merge(composition, on=['build', *KEYS], validate='one_to_one')
    ip_by_peaks = runs.groupby(['build', 'opinion_peak_count']).ip.agg(
        n='size', minimum='min', median='median', mean='mean', maximum='max').reset_index()
    ip_by_composition = cells[cells.triple == 0].groupby('double').ip.agg(
        cells='size', median='median', minimum='min', maximum='max').reset_index()
    differences = runs.pivot(index=['task', 'replicate', *KEYS], columns='build', values=list(METRICS))
    paired = differences.xs('current', axis=1, level='build')-differences.xs('march', axis=1, level='build')
    paired = paired.reset_index()
    blocks = paired.groupby('replicate')[list(METRICS)].mean()
    estimates = []
    for metric in METRICS:
        means = runs.groupby('build')[metric].mean()
        estimates.append(dict(metric=metric, march_mean=float(means.march), current_mean=float(means.current),
                              **_estimate(blocks[metric])))
    indices = runs.pivot(index='task', columns='build', values=['iw', 'opinion_peak_count'])
    flags = []
    for cutoff in (.5, .55, .6, .65, .7):
        same = (indices['iw'].current >= cutoff) == (indices['iw'].march >= cutoff)
        flags.append(dict(cutoff=cutoff, n=len(same), same_group=int(same.sum()), agreement=float(same.mean())))
    modes = pd.crosstab(indices['opinion_peak_count'].march, indices['opinion_peak_count'].current,
                        dropna=False).rename_axis(index='march_peaks', columns='current_peaks')
    transitions = modes.stack().rename('count').reset_index()
    algorithm_blocks = []
    for (build, replicate, alpha, q), group in runs.groupby(['build', 'replicate', 'alpha', 'q']):
        opinion, structure = group[group.setting != 'st0'], group[group.setting == 'st0']
        algorithm_blocks.append(dict(build=build, replicate=replicate, alpha=alpha, q=q,
                                     iw_contrast=float(opinion.iw.mean()-structure.iw.mean()),
                                     triads_contrast=float(opinion.triads.mean()-structure.triads.mean())))
    algorithm_blocks = pd.DataFrame(algorithm_blocks)
    algorithm = []
    for (alpha, q), group in algorithm_blocks.groupby(['alpha', 'q']):
        for metric in ('iw_contrast', 'triads_contrast'):
            pivot = group.pivot(index='replicate', columns='build', values=metric)
            algorithm.append(dict(alpha=alpha, q=q, metric=metric, march_mean=float(pivot.march.mean()),
                                  current_mean=float(pivot.current.mean()), **_estimate(pivot.current-pivot.march)))
    endpoint = runs.groupby(['build', 'setting']).agg(
        n=('task', 'size'), capped=('stop_reason', lambda v: int((v == 'max_steps').sum())),
        mean_steps=('stop_step', 'mean'), single_peak=('opinion_peak_count', lambda v: int((v == 1).sum())),
        multi_peak=('opinion_peak_count', lambda v: int((v > 1).sum()))).reset_index()
    return dict(cell_means=cells, paired_differences=paired, seed_block_means=blocks.reset_index(),
                metric_summary=pd.DataFrame(estimates), cutoff_agreement=pd.DataFrame(flags),
                peak_transitions=transitions, algorithm_contrasts=pd.DataFrame(algorithm),
                endpoint_counts=endpoint, ip_by_peak_count=ip_by_peaks,
                cell_ip_by_double_count=ip_by_composition)


def _figure(tables, runs, curves, opinions, output):
    setup_paper_params()
    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), constrained_layout=True)
    markers = dict(zip(SETTINGS, ('o', 's', '^', 'D'), strict=True))
    colors = dict(zip(SETTINGS, ('C0', 'C1', 'C2', 'C3'), strict=True))
    cells = tables['cell_means']
    for ax, metric, title in zip(axes[0], ('iw', 'ip', 'triads'),
                                 (r'Pathway index $I_w$', r'Terminal $I_p$', 'Closed triads'), strict=True):
        values = cells.pivot(index=KEYS, columns='build', values=metric).reset_index()
        if metric == 'triads':
            bounds = (1e3, 2e5)
            if ((values[list(VERSIONS)] < bounds[0]) | (values[list(VERSIONS)] > bounds[1])).any().any():
                raise ValueError('triad cell means exceed the main-paper display range')
            ax.set_xscale('log')
            ax.set_yscale('log')
        else:
            lower = min(0., float(values[list(VERSIONS)].min().min()))
            upper = max(1., float(values[list(VERSIONS)].max().max()))
            bounds = (lower-.04*(upper-lower), upper+.04*(upper-lower))
        ax.plot(bounds, bounds, color='0.65', linestyle='--', lw=1, zorder=0)
        for setting in SETTINGS:
            part = values[values.setting == setting]
            ax.scatter(part.march, part.current, s=26, marker=markers[setting], facecolors='none',
                       edgecolors=colors[setting], lw=1, alpha=.85, label=setting.title())
        ax.set(xlabel='March reconstruction', ylabel='Refactored', title=title, xlim=bounds, ylim=bounds)
        ax.set_aspect('equal', adjustable='box')
        if metric != 'triads':
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
        if metric == 'ip':
            point = _select(values, {k: CASE[k] for k in KEYS}).iloc[0]
            ax.annotate('Case in (e–f)', xy=(point.march, point.current), xytext=(.18, .43),
                        textcoords='axes fraction', fontsize=9, arrowprops={'arrowstyle': '-', 'color': '.4'})
    axes[0, 0].legend(ncol=2, fontsize=9, loc='upper left', handletextpad=.3, columnspacing=.7)
    paired = tables['paired_differences']
    absolute = np.sort(paired.iw.abs().to_numpy())
    ax = axes[1, 0]
    ax.step(np.r_[0., absolute], np.r_[0., np.arange(1, len(absolute)+1)/len(absolute)], where='post', color='C0')
    median, upper = np.quantile(absolute, (.5, .95))
    ax.plot([median, upper], [.5, .95], 'o', color='C0', ms=4)
    ax.annotate(f'Maximum = {absolute[-1]:.3f}', xy=(absolute[-1], 1), xytext=(.98, .65),
                textcoords='axes fraction', ha='right', fontsize=10, arrowprops={'arrowstyle': '-', 'color': '.4'})
    ax.text(.98, .13, f'Median = {median:.4f}\n95th percentile = {upper:.4f}',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=10)
    ax.set(title=r'Individual $I_w$ differences', xlabel=r'$|I_w^{\mathrm{refactored}}-I_w^{\mathrm{March}}|$',
           ylabel='Cumulative fraction of pairs', xlim=(0, absolute[-1]*1.06), ylim=(0, 1.04))
    ax.xaxis.set_major_locator(MaxNLocator(4))
    for build, color, label in zip(VERSIONS, ('C0', 'C1'), ('March reconstruction', 'Refactored'), strict=True):
        curve = curves[curves.build == build].sort_values('step')
        axes[1, 1].plot(curve.step, curve.ip, color=color, lw=1.6, label=label)
        values = opinions[opinions.build == build].sort_values('node').opinion.to_numpy()
        grid = np.linspace(-1., 1., 1001)
        axes[1, 2].plot(grid, get_kde_pdf(values, .1, -1, 1)(grid), color=color, lw=1.6, label=label)
    axes[1, 1].set(title='Selected Op6 trajectory', xlabel='Completed step', ylabel=r'$I_p$', xlim=(0, 20000))
    axes[1, 1].ticklabel_format(axis='x', style='sci', scilimits=(4, 4), useMathText=True)
    axes[1, 1].legend(fontsize=9, loc='upper left')
    axes[1, 2].set(title='Selected terminal opinions', xlabel='Opinion', ylabel='KDE density', xlim=(-1, 1))
    for letter, ax in zip('abcdef', axes.flat, strict=True):
        ax.set_box_aspect(1)
        ax.text(-.14, 1.07, f'({letter})', transform=ax.transAxes, fontsize=12, va='top')
        ax.spines[['top', 'right']].set_visible(False)
    for suffix in ('pdf', 'png'):
        fig.savefig(output/f'{STEM}.{suffix}', dpi=240, bbox_inches='tight')
    plt.close(fig)


def render(dataset, case_review, output):
    dataset, case_review, output = (resolve_path(p, base=Path.cwd()) for p in (dataset, case_review, output))
    if output in (dataset, case_review) or output in dataset.parents or output in case_review.parents:
        raise ValueError('use a separate output directory')
    runs, curves, opinions, verified, study, receipt = _read(dataset, case_review)
    output.mkdir(parents=True, exist_ok=True)
    tables = _summaries(runs)
    for name, frame in tables.items():
        _table(output, name, frame)
    case = _select(runs, CASE)
    _table(output, 'selected_case', case)
    largest = tables['paired_differences'].assign(abs_iw=lambda f: f.iw.abs()).nlargest(8, 'abs_iw')
    _table(output, 'largest_pathway_differences', largest)
    _figure(tables, runs, curves, opinions, output)
    result = dict(state='complete', created_at_utc=datetime.now(timezone.utc).isoformat(),
        source_dataset=portable_path(dataset, base=output), analysis_sha256=verified['analysis_sha256'], study_sha256=sha(dataset/'study.json'),
        selected_versions={key: dict(git_head=study['builds'][key]['inputs']['git_head'],
                                     binary_sha256=study['builds'][key]['binary_sha256']) for key in VERSIONS},
        case_review=portable_path(case_review, base=output), case_table_sha256=receipt['outputs']['summary.sqlite'], selected_case=CASE,
        renderer_sha256=sha(Path(__file__)), plot_style='common.plotting.setup_paper_params, serif/CM, 12-inch width',
        conditions=768, trajectories=1536, cells=96, independent_seed_blocks=8,
        interval_unit='mean within replicate across all 96 declared cells, then t interval over eight replicates',
        notes='Read-only two-version subset. No solver run; no claim of prespecified statistical equivalence. '
              'Case selected after inspection to illustrate persistent three-mode outcomes, not a typical random run.',
        files={p.name: sha(p) for p in sorted(output.iterdir()) if p.suffix in ('.csv', '.pdf', '.png')})
    atomic_json(output/'figure_manifest.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--case-review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    result = render(args.dataset, args.case_review, args.output)
    print(json.dumps({k: result[k] for k in ('state', 'conditions', 'cells', 'independent_seed_blocks')}, indent=2))


if __name__ == '__main__':
    main()
