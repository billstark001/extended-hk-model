"""Render version contrasts and timings without rebuilding or rerunning a solver."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from common.io.json import atomic_json, sha
from common.io.references import portable_path, resolve_path
from common.plotting import setup_paper_params
from common.plotting.figures import save
from common.statistics import student_t_mean_interval
from common.storage.tables import RowTables
from experiments.paper.validation.simulator_audit import design

BUILDS = design.BUILDS
SETTINGS = tuple(design.SETTINGS)
NAMES = {'march': 'March reconstruction', 'pre_fix': 'Pre-fix', 'current': 'Current'}
COLORS = dict(zip(BUILDS, ('#7570b3', '#d95f02', '#1b9e77'), strict=True))
INDICES = {'ip': r'$I_p$', 'is_index': r'$I_s$', 'ih': r'$I_h$', 'iw': r'$I_w$'}
NETWORK = {'triads': 'Transitive triads', 'indegree_std': 'In-degree SD',
           'outdegree_std': 'Out-degree SD', 'rewires': 'Successful rewires'}
PAIRS = tuple(combinations(BUILDS, 2))


def _estimate(values):
    return asdict(student_t_mean_interval(pd.Series(values).dropna().to_numpy(float)))


def _summarize(frame, keys, value):
    return pd.DataFrame([dict(zip(keys, key, strict=True), **_estimate(group[value]))
                         for key, group in frame.groupby(keys, sort=False)])


def _export(output, tables):
    with RowTables(output/'summary.sqlite') as database:
        for name, frame in tables.items():
            database.reset(name)
            database.append(name, frame.astype(object).where(pd.notna(frame), None).to_dict('records'))
            frame.to_csv(output/(name+'.csv'), index=False)


def _forest(summary, metrics, output, stem):
    order = [(left, right, setting) for left, right in PAIRS for setting in SETTINGS]
    fig, axes = plt.subplots(1, len(metrics), figsize=(17, 6.8), sharey=True, constrained_layout=True)
    for ax, (metric, title) in zip(axes, metrics.items(), strict=True):
        ax.axvline(0, color='0.65', lw=.8)
        for index, (left, right, setting) in enumerate(order):
            row = summary[(summary.left == left) & (summary.right == right)
                          & (summary.setting == setting) & (summary.metric == metric)].iloc[0]
            color = ('#7570b3', '#d95f02', '#1b9e77')[index//len(SETTINGS)]
            ax.plot(row['mean'], index, 'o', color=color, ms=4)
            if pd.notna(row['lo']):
                ax.hlines(index, row['lo'], row['hi'], color=color)
        for divider in (3.5, 7.5):
            ax.axhline(divider, color='0.85', lw=.7)
        ax.set(title=title, xlabel='Right minus left', yticks=range(len(order)),
               yticklabels=[f'{setting.title()} | {NAMES[left]} → {NAMES[right]}' for left, right, setting in order])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.ticklabel_format(axis='x', style='sci', scilimits=(-3, 4), useMathText=True)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle('Paired changes across the fixed grid | 95% t intervals over 8 seed blocks\n'
                 'Within each setting and seed, average the 6 × 4 parameter cells first')
    save(fig, output/stem)


def _endpoint_map(runs, output):
    means = runs.groupby(['build', 'setting', 'alpha', 'q', 'p']).iw.mean()
    values = means.to_numpy()
    fig, axes = plt.subplots(4, 3, figsize=(13, 13), constrained_layout=True)
    for row, setting in enumerate(SETTINGS):
        for column, build in enumerate(BUILDS):
            matrix = np.array([[means.loc[build, setting, a, q, p] for p in design.REPOSTS]
                               for a, q in design.POINTS])
            ax = axes[row, column]
            image = ax.imshow(matrix, vmin=values.min(), vmax=values.max(), cmap='viridis', aspect='auto')
            ax.set(title=f'{setting.title()} | {NAMES[build]}', xticks=range(4),
                   xticklabels=[f'{p:g}' for p in design.REPOSTS], xlabel='Repost probability p',
                   yticks=range(6), yticklabels=[f'{a:g}, {q:g}' for a, q in design.POINTS], ylabel='α, q')
            midpoint = (values.min()+values.max())/2
            for i, j in np.ndindex(matrix.shape):
                ax.text(j, i, f'{matrix[i,j]:.3f}', ha='center', va='center', fontsize=8,
                        color='white' if matrix[i,j] < midpoint else 'black')
    fig.colorbar(image, ax=axes, label=r'Mean signed $I_w$ (endpoint completed)', shrink=.65)
    fig.suptitle('Canonical pathway index | all three versions | 8 paired initial states per cell')
    save(fig, output/'iw_by_cell')


def _difference_map(differences, output):
    frame = differences[(differences.left == 'pre_fix') & (differences.right == 'current')]
    means = frame.groupby(['setting', 'metric', 'alpha', 'q', 'p']).difference.mean()
    fig, axes = plt.subplots(4, 4, figsize=(17, 13), constrained_layout=True)
    for column, (metric, title) in enumerate(INDICES.items()):
        limit = max(float(frame.loc[frame.metric == metric].groupby(['setting', 'alpha', 'q', 'p']).difference.mean().abs().max()), 1e-8)
        exponent = int(np.floor(np.log10(limit)))
        scale = 10.**exponent
        unit = rf'$10^{{{exponent}}}$ units'
        for row, setting in enumerate(SETTINGS):
            matrix = np.array([[means.loc[setting, metric, a, q, p] for p in design.REPOSTS]
                               for a, q in design.POINTS])
            ax = axes[row, column]
            image = ax.imshow(matrix/scale, vmin=-limit/scale, vmax=limit/scale, cmap='RdBu_r', aspect='auto')
            ax.set(title=f'{setting.title()} | Δ{title} ({unit})', xticks=range(4),
                   xticklabels=[f'{p:g}' for p in design.REPOSTS], xlabel='p',
                   yticks=range(6), yticklabels=[f'{a:g}, {q:g}' for a, q in design.POINTS], ylabel='α, q')
            for i, j in np.ndindex(matrix.shape):
                number = matrix[i,j]/scale
                text = '0' if abs(number) < .005 else f'{number:+.2f}'
                ax.text(j, i, text, ha='center', va='center', fontsize=8,
                        color='white' if abs(matrix[i,j]) > .65*limit else 'black')
        fig.colorbar(image, ax=axes[:, column], shrink=.6, label='Mean paired difference (column units)')
    fig.suptitle('Current minus pre-fix | n=8 paired seeds per cell | a shared scale per metric\n'
                 'Annotations rounded to two decimals in column units; exact values in paired_by_cell.csv')
    save(fig, output/'current_minus_prefix_by_cell')


def _timing(runs, output):
    frame = runs.assign(cap=(runs.stop_reason == 'max_steps').astype(float))
    blocks = frame.groupby(['build', 'replicate']).agg(
        mean_model_seconds=('model_seconds', 'mean'), mean_native_seconds=('native_seconds', 'mean'),
        mean_wall_seconds=('wall_seconds', 'mean'), total_model_seconds=('model_seconds', 'sum'),
        total_steps=('stop_step', 'sum'), cap_fraction=('cap', 'mean')).reset_index()
    blocks['model_ms_per_step'] = 1000*blocks.total_model_seconds/blocks.total_steps
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for ax, metric, title in zip(axes[0], ('mean_model_seconds', 'model_ms_per_step'),
                                 ('Mean model duration per run (s)', 'Total model time / total completed steps (ms)')):
        for index, build in enumerate(BUILDS):
            estimate = _estimate(blocks.loc[blocks.build == build, metric])
            ax.plot(index, estimate['mean'], 'o', color=COLORS[build])
            ax.vlines(index, estimate['lo'], estimate['hi'], color=COLORS[build])
        ax.set(xticks=range(3), xticklabels=[NAMES[b] for b in BUILDS], ylabel=title)
    for ax, metric, title in zip(axes[1], ('cap', 'stop_step'),
                                 ('Fraction reaching the 20,000-step cap', 'Mean completed updates')):
        grouped = frame.groupby(['build', 'setting', 'replicate'])[metric].mean()
        for index, build in enumerate(BUILDS):
            x = np.arange(4)+(index-1)*.2
            estimates = [_estimate(grouped.loc[build, setting]) for setting in SETTINGS]
            y = np.array([e['mean'] for e in estimates])
            ax.errorbar(x, y, yerr=np.array([[e['mean']-e['lo'] for e in estimates],
                                            [e['hi']-e['mean'] for e in estimates]]),
                        fmt='o', ms=4, color=COLORS[build], capsize=2, label=NAMES[build])
        ax.set(xticks=range(4), xticklabels=[s.title() for s in SETTINGS], ylabel=title)
    axes[1, 0].legend(fontsize=9)
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Operational timings and stopping | 95% t intervals over 8 seed blocks\n'
                 '12-task concurrent campaign; compilation and measurement excluded from model time')
    save(fig, output/'runtime_and_stopping')
    return blocks


def _divergence(frame, output):
    source = frame.copy()
    fields = {'opinion_diff': 'First exact opinion difference', 'graph_diff': 'First directed graph difference',
              'length_diff': 'Different stopping lengths'}
    for name, column in zip(fields, ('first_opinion_difference_step', 'first_graph_difference_step',
                                     'first_length_difference_step'), strict=True):
        source[name] = source[column].notna().astype(float)
    blocks = source.groupby(['left', 'right', 'setting', 'replicate'])[list(fields)].mean().reset_index()
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for ax, (metric, title) in zip(axes, fields.items(), strict=True):
        for index, (left, right) in enumerate(PAIRS):
            selected = blocks[(blocks.left == left) & (blocks.right == right)]
            estimates = [_estimate(selected.loc[selected.setting == setting, metric]) for setting in SETTINGS]
            x = np.arange(4)+(index-1)*.2
            y = np.array([e['mean'] for e in estimates])
            ax.errorbar(x, y, yerr=np.array([[e['mean']-e['lo'] for e in estimates],
                                            [e['hi']-e['mean'] for e in estimates]]),
                        fmt='o', capsize=2, ms=4, label=f'{NAMES[left]} → {NAMES[right]}')
            rows.extend(dict(left=left, right=right, setting=setting, metric=metric, **estimate)
                        for setting, estimate in zip(SETTINGS, estimates, strict=True))
        ax.set(title=title, ylabel='Fraction of conditions', xticks=range(4),
               xticklabels=[s.title() for s in SETTINGS])
        ax.spines[['top', 'right']].set_visible(False)
    axes[-1].legend(loc='lower center', bbox_to_anchor=(.5, 1.15), fontsize=8)
    fig.suptitle('Exact trajectory diagnostics | 95% t intervals over 8 seed blocks', y=1.1)
    save(fig, output/'physical_divergence')
    return pd.DataFrame(rows)


def _degree_cdf(frame, output):
    frame['fraction'] = frame['n']/frame.groupby(['build', 'setting'])['n'].transform('sum')
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, setting in zip(axes.flat, SETTINGS, strict=True):
        for build in BUILDS:
            block = frame[(frame.build == build) & (frame.setting == setting)].sort_values('indegree')
            ax.step(block.indegree, block.fraction.cumsum(), where='post', label=NAMES[build], color=COLORS[build])
        ax.set(title=setting.title(), xlabel='Terminal in-degree', ylabel='Cumulative node fraction')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle('Terminal in-degree distributions | all declared cells and seeds\n'
                 'Pooled node distributions are descriptive; nodes are not independent repeats')
    save(fig, output/'indegree_distributions')
    return frame


def _trajectories(frame, output):
    for metric, label in (('ip', r'$I_p$'), ('ih', r'$I_h$')):
        fig, axes = plt.subplots(6, 4, figsize=(15, 15), constrained_layout=True)
        for row, (alpha, q) in enumerate(design.POINTS):
            for column, setting in enumerate(SETTINGS):
                ax = axes[row, column]
                selected = frame[(frame.alpha == alpha) & (frame.q == q) & (frame.setting == setting)]
                for build in BUILDS:
                    path = selected[selected.build == build].sort_values('step')
                    ax.plot(path.step, path[metric], lw=1, color=COLORS[build])
                    ax.plot(path.step.iloc[-1], path[metric].iloc[-1], 'o', ms=3, color=COLORS[build])
                ax.set(title=f'{setting.title()} | α={alpha:g}, q={q:g}', xlabel='Completed updates', ylabel=label)
                ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle(f'Canonical {label} trajectories | p=0.1, seed block r00\n'
                     'Prespecified first block; each curve ends at its actual stop; no post-stop padding')
        fig.legend(handles=[Line2D([], [], color=COLORS[b], label=NAMES[b]) for b in BUILDS],
                   loc='outside lower center', ncols=3)
        save(fig, output/f'example_{metric}_trajectories')


def render(dataset, output):
    dataset, output = resolve_path(dataset, base=Path.cwd()), Path(output).resolve()
    if dataset == output or output in dataset.parents:
        raise ValueError('use a separate figure directory')
    receipt = json.loads((dataset/'verification.json').read_text())
    manifest = json.loads((dataset/'study.json').read_text())
    database_sha = sha(dataset/'analysis.sqlite')
    if receipt.get('state') != 'complete' or receipt.get('scope') != 'full' or database_sha != receipt['analysis_sha256']:
        raise ValueError('complete authenticated full-study analysis required')
    with RowTables(dataset/'analysis.sqlite', readonly=True) as database:
        runs = pd.DataFrame(database.rows('runs'))
        differences = pd.DataFrame(database.rows('paired_differences'))
        divergences = pd.DataFrame(database.rows('first_divergence'))
        examples = pd.read_sql_query('SELECT * FROM trajectories WHERE p=0.1 AND replicate=0', database.connection)
        degrees = pd.read_sql_query('SELECT build,setting,indegree,COUNT(*) AS n FROM degrees '
                                    'GROUP BY build,setting,indegree', database.connection)
        original_timing = pd.DataFrame(database.rows('timing_by_build'))
    expected = {(task['id'], build) for task in manifest['tasks'] for build in BUILDS}
    if runs.duplicated(['task', 'build']).any() or set(zip(runs.task, runs.build)) != expected:
        raise ValueError('run coverage does not match the frozen study')
    if runs.groupby('task').initial_physical_sha256.nunique().max() != 1:
        raise ValueError('physical initialization is not paired')
    if runs[runs.build.isin(('pre_fix', 'current'))].groupby('task').initial_rng_sha256.nunique().max() != 1:
        raise ValueError('modern RNG initialization is not paired')
    if set(runs.replicate) != set(range(8)) or len(runs) != 2304:
        raise ValueError('this renderer requires the full 8-block, 2304-trajectory design')
    if differences.duplicated(['task', 'left', 'right', 'metric']).any():
        raise ValueError('duplicate paired contrast')
    output.mkdir(parents=True, exist_ok=True)
    setup_paper_params()
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9, 'figure.titlesize': 13})
    cell = _summarize(differences, ['left', 'right', 'setting', 'alpha', 'q', 'p', 'metric'], 'difference')
    within = differences.groupby(['left', 'right', 'setting', 'replicate', 'metric']).difference.mean().reset_index()
    paired = _summarize(within, ['left', 'right', 'setting', 'metric'], 'difference')
    overall_blocks = differences.groupby(['left', 'right', 'replicate', 'metric']).difference.mean().reset_index()
    overall = _summarize(overall_blocks, ['left', 'right', 'metric'], 'difference')
    _forest(paired, INDICES, output, 'paired_canonical_indices')
    _forest(paired, NETWORK, output, 'paired_network_metrics')
    _endpoint_map(runs, output)
    _difference_map(differences, output)
    timing_blocks = _timing(runs, output)
    divergence_summary = _divergence(divergences, output)
    degree_distribution = _degree_cdf(degrees, output)
    _trajectories(examples, output)
    tables = dict(paired_by_cell=cell, paired_by_setting=paired, paired_overall=overall,
                  paired_seed_blocks=within, timing_seed_blocks=timing_blocks,
                  timing_original=original_timing, divergence_summary=divergence_summary,
                  indegree_distribution=degree_distribution,
                  stop_counts=runs.groupby(['build', 'setting', 'stop_reason']).size().reset_index(name='n'))
    _export(output, tables)
    notes = (
        '# Three-version simulator audit figures\n\n'
        'All 2,304 trajectories and 768 paired conditions are included. Inputs are read only from the authenticated analysis.sqlite; no solver is rebuilt or rerun.\n\n'
        'Per-cell comparisons use eight paired seeds. Summaries over cells average differences within each seed block before computing a two-sided 95% Student t interval over eight block means. These intervals describe the fixed declared grid; cells and treatment arms are not counted as independent initial states. Intervals are descriptive, with no multiplicity adjustment or pass/fail threshold.\n\n'
        'Signed canonical indices retain their actual values, including negative I_p or I_w above one; plots do not clip to a presumed [0,1] range. Cap-reaching runs are retained. Histories have their actual endpoints without padding.\n\n'
        'runtime_and_stopping uses original measured durations from the 12-task concurrent campaign. Model time excludes encoding/measurement; build time is separate in the source tables. Timing differences include different dynamics and workloads and are not isolated performance benchmarks.\n\n'
        'physical_divergence reports exact saved opinion/edge/length differences, not an observed exact-tie frequency. March is the deterministic reconstruction, not an authenticated data3 producing commit. No full-main-scan validity or rerun gate is inferred here.\n\n'
        'example_ip_trajectories and example_ih_trajectories use p=0.1 and the prespecified first seed block r00, at all six alpha/q pairs and all four settings. They illustrate individual paths and are not ensemble means.\n\n'
        'Figures are available as PDF and PNG. Summary tables are in summary.sqlite, with CSV exports. paired_by_cell preserves heterogeneity; paired_by_setting and paired_overall preserve the independent seed-block unit.\n'
    )
    (output/'README.md').write_text(notes, encoding='utf-8', newline='\n')
    result = dict(state='complete', created_at_utc=datetime.now(timezone.utc).isoformat(),
                  source_dataset=portable_path(dataset, base=output), source_analysis_sha256=database_sha,
                  source_study_sha256=sha(dataset/'study.json'), renderer_sha256=sha(Path(__file__)),
                  trajectories=len(runs), independent_seed_blocks=8, confidence=.95,
                  interval_unit='seed-block mean across the fixed cells',
                  figures={p.name: sha(p) for p in sorted(output.iterdir()) if p.suffix in ('.pdf', '.png')})
    atomic_json(output/'figure_manifest.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(render(args.dataset, args.output), indent=2))


if __name__ == '__main__':
    main()
