"""Review the Op6 outlier using authenticated saved histories, without simulations."""
from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import beta

from common.io.json import atomic_json, fingerprint, sha
from common.io.references import portable_path, resolve_path
from common.numerics.kde import get_kde_pdf
from common.plotting import setup_paper_params
from common.plotting.figures import save
from common.statistics import student_t_mean_interval
from common.storage.documents import decode_document
from common.storage.tables import RowTables
from ehk.analysis.records import ScenarioStatistics
from ehk.metrics.density import evaluate_density
from ehk.metrics.polarization import DistanceCalculator, opinion_peak_count
from ehk.metrics.trajectory import pathway_index
from experiments.paper.validation.simulator_audit.analysis import GraphReplay, read_history
from experiments.paper.validation.simulator_audit.figures.__main__ import BUILDS, COLORS, NAMES, _export

CELL = dict(alpha=.01, q=.1, p=.5, setting='op6')
FOCUS = (4, 5, 7)
GRID = np.linspace(-1., 1., 1001)


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _modes(opinions):
    density = get_kde_pdf(opinions, .1, -1, 1)(GRID)
    padded, _ = find_peaks(np.pad(density, 1), height=density.max()*.1, distance=50)
    indices = padded-1
    cuts = [float(GRID[left+np.argmin(density[left:right+1])])
            for left, right in zip(indices[:-1], indices[1:], strict=True)]
    labels = np.searchsorted(cuts, opinions)
    masses = np.bincount(labels, minlength=len(indices))/len(opinions)
    return GRID[indices].tolist(), masses.tolist(), density


def _components(opinions, epsilon):
    order = np.argsort(opinions, kind='stable')
    ordered = opinions[order]
    groups = np.split(order, np.flatnonzero(np.diff(ordered) > epsilon)+1)
    labels = np.empty(len(opinions), dtype=int)
    records = []
    for index, nodes in enumerate(groups):
        values = opinions[nodes]
        labels[nodes] = index
        records.append(dict(component=index, size=len(nodes), mass=len(nodes)/len(opinions),
                            mean=float(values.mean()), lo=float(values.min()), hi=float(values.max()),
                            diameter=float(np.ptp(values))))
    return labels, records


def _archived(databases, *, base):
    if not databases:
        return pd.DataFrame()
    sql = """SELECT body FROM documents WHERE namespace='ehk-paper-statistics-v3'
        AND json_extract(body,'$.decay')=.01 AND json_extract(body,'$.rewiring')=.1
        AND json_extract(body,'$.repost_rate')=.5
        AND json_extract(body,'$.post_retain_count') IN (0,2,6)
        AND json_extract(body,'$.complete')=1 AND COALESCE(json_extract(body,'$.stale'),0)=0"""
    rows = []
    for database in databases:
        with sqlite3.connect(database.as_uri()+'?mode=ro', uri=True) as connection:
            records = [ScenarioStatistics.from_wire(decode_document(json.loads(body)))
                       for (body,) in connection.execute(sql)]
        rows.extend(dict(source_database=portable_path(database, base=base), origin=r.origin, name=r.name, policy=r.recsys_type,
                              history=r.post_retain_count, analysis_id=r.analysis_id,
                              peaks=r.last_opinion_peak_count, ip=float(r.p_index[-1]),
                              iw=r.pathway_integral, stop_step=r.step,
                              active_window_mean=r.g_index_mean_active,
                              endpoint_complement=r.endpoint_complement)
                    for r in records)
    frame = pd.DataFrame(rows)
    if frame.duplicated(['origin', 'name']).any():
        raise ValueError('ambiguous or duplicate archived origin/run identities')
    return frame


def _main_scan_context(dataset):
    with RowTables(dataset/'analysis.sqlite', readonly=True) as database:
        runs = pd.DataFrame(database.rows('runs'))
        curves = pd.read_sql_query("SELECT * FROM trajectories WHERE alpha=? AND q=? AND setting!='st0'",
                                   database.connection, params=(CELL['alpha'], CELL['q']))
        differences = pd.read_sql_query("SELECT * FROM paired_differences WHERE [left]='pre_fix' AND [right]='current' AND metric='ip'",
                                        database.connection)
    part = runs[(runs.alpha == CELL['alpha']) & (runs.q == CELL['q']) & (runs.setting != 'st0')].copy()
    variation = curves.sort_values('step').groupby(['task', 'build']).ip.agg(lambda v: float(np.abs(np.diff(v)).sum()))
    part = part.merge(variation.rename('ip_total_variation'), on=['task', 'build'], validate='one_to_one')
    summaries = []
    for build, group in part.groupby('build'):
        single = group[group.opinion_peak_count == 1]
        summaries.append(dict(build=build, n=len(group), mean_iw=float(group.iw.mean()),
                              single_peak_n=len(single), single_peak_mean_tv=float(single.ip_total_variation.mean())))
    effects = []
    for scope, frame, metric in [('all_p_and_opinion_histories', part, 'iw'),
                                  ('p0.5_all_opinion_histories', part[part.p == .5], 'ip')]:
        blocks = frame.groupby(['replicate', 'build'])[metric].mean().unstack()
        effects.append(dict(scope=scope, metric=metric, **asdict(student_t_mean_interval((blocks.current-blocks.pre_fix).to_numpy()))))
    single = part[part.opinion_peak_count == 1]
    modern = single[single.build.isin(('pre_fix', 'current'))]
    if modern.groupby('task').build.nunique().min() != 2:
        raise ValueError('single-peak membership differs between the two modern builds')
    blocks = modern.groupby(['replicate', 'build']).ip_total_variation.mean().unstack()
    effects.append(dict(scope='single_peak_all_p_and_opinion_histories', metric='ip_total_variation',
                        **asdict(student_t_mean_interval((blocks.current-blocks.pre_fix).to_numpy()))))
    excluded = np.logical_and.reduce([differences[k] == v for k, v in CELL.items()])
    effects.append(dict(scope='full_audit_excluding_selected_cell_diagnostic_only', metric='ip',
                        **asdict(student_t_mean_interval(differences[~excluded].groupby('replicate').difference.mean().to_numpy()))))
    return dict(main_scan_pool=pd.DataFrame(summaries), main_scan_contrasts=pd.DataFrame(effects))


def collect(dataset, output, archived_databases):
    study = _read_json(dataset/'study.json')
    verification = _read_json(dataset/'verification.json')
    if sha(dataset/'analysis.sqlite') != verification['analysis_sha256']:
        raise ValueError('analysis database differs from its verification receipt')
    with RowTables(dataset/'analysis.sqlite', readonly=True) as database:
        runs = pd.DataFrame(database.rows('runs'))
        divergence = pd.DataFrame(database.rows('first_divergence'))
    selected = runs[np.logical_and.reduce([runs[k] == v for k, v in CELL.items()])].copy()
    if len(selected) != 24 or selected.duplicated(['replicate', 'build']).any():
        raise ValueError('the outlier review requires eight complete three-version blocks')
    output.mkdir(parents=True, exist_ok=True)
    summaries, snapshots, components, nodes, numerical, sampling, densities = [], [], [], [], [], [], []
    bundles, authenticated = {}, {}
    calculator = DistanceCalculator()
    for row in selected.sort_values(['replicate', 'build']).to_dict('records'):
        build, replicate = row['build'], int(row['replicate'])
        label = f'{build}_r{replicate:02}'
        root = dataset/'runs'/row['task']/build
        request, receipt = _read_json(root/'request.json'), _read_json(root/'receipt.json')
        binding = fingerprint(dict(request=request, binary_sha256=study['builds'][build]['binary_sha256'],
                                   measurement=study['measurement']))
        if binding != receipt['binding_sha256']:
            raise ValueError(f'changed run binding: {label}')
        for name, expected in receipt['files'].items():
            if sha(root/name) != expected:
                raise ValueError(f'changed run file: {label}/{name}')
        authenticated[label] = receipt
        measurement = _read_json(root/'measurements.json')
        for key, value in measurement['summary'].items():
            if row[key] != value:
                raise ValueError(f'analysis row differs from saved measurement: {label}/{key}')
        initial, done, opinions, rewires = read_history(root/'history.jsonl.gz', request)
        if initial != measurement['initial']:
            raise ValueError('history and measurement initial certificates differ')
        if fingerprint(initial['initial']) != row['initial_physical_sha256']:
            raise ValueError('physical certificate differs from the analysis')
        if fingerprint(initial['initial_rng']) != row['initial_rng_sha256']:
            raise ValueError('RNG certificate differs from the analysis')
        terminal = opinions[-1]
        epsilon, stop = request['epsilon'], done['stop_step']
        graph = GraphReplay(initial['initial'], rewires)(stop)
        if sum(map(len, rewires)) != row['rewires']:
            raise ValueError('successful rewiring count differs from the analysis')
        labels, groups = _components(terminal, epsilon)
        for group in groups:
            components.append(dict(build=build, replicate=replicate, **group))
        for node, value in enumerate(terminal):
            nodes.append(dict(build=build, replicate=replicate, node=node,
                              opinion=float(value), confidence_component=int(labels[node])))
        modes, masses, _ = _modes(terminal)
        if len(modes) != row['opinion_peak_count'] or len(modes) != opinion_peak_count(terminal):
            raise ValueError('endpoint KDE peak count differs from saved measurement')
        steps = np.unique(np.r_[np.arange(0, stop+1, 500), stop]).astype(int)
        first_three = None
        for step in steps:
            locations, weights, _ = _modes(opinions[step])
            _, clusters = _components(opinions[step], epsilon)
            if len(locations) >= 3 and first_three is None:
                first_three = int(step)
            snapshots.append(dict(build=build, replicate=replicate, step=int(step),
                                  modes=len(locations), locations=json.dumps(locations),
                                  masses=json.dumps(weights), confidence_components=len(clusters),
                                  variance=float(opinions[step].var())))
        curves = pd.DataFrame(measurement['trajectories'])
        p, h = curves.ip.to_numpy(), curves.ih.to_numpy()
        area = float(np.sum(.5*(h[:-1]+h[1:])*np.diff(p)))
        completion = float((1-p[-1])*h[-1])
        by_parts = float(h[-1]-p[0]*h[0]-np.sum(.5*(p[:-1]+p[1:])*np.diff(h)))
        if not np.allclose([area+completion, by_parts, pathway_index(p, h)], row['iw'], rtol=0, atol=1e-12):
            raise ValueError('pathway decomposition disagrees with canonical I_w')
        prepared = calculator.prepare_opinion(terminal, epsilon, random_state=stop)
        binned = calculator.opinion_index(prepared)
        exact = calculator.opinion_index(prepared, method='exact')
        finer = calculator.opinion_index(prepared, bins=8161)
        if not np.isclose(binned, row['ip'], rtol=0, atol=1e-12):
            raise ValueError('endpoint I_p does not reproduce from saved opinions')
        numerical.append(dict(build=build, replicate=replicate, original=row['ip'],
                              b4081=binned, exact_same_sample=exact, b8161=finer,
                              b4081_minus_exact=binned-exact, separation=prepared.separation))
        for seed in range(20):
            value = calculator.opinion_index(calculator.prepare_opinion(terminal, epsilon, random_state=seed))
            sampling.append(dict(build=build, replicate=replicate, measurement_seed=seed, ip=value))
        for axis, observed, clustered, random in zip(calculator.axis,
                evaluate_density(prepared.density, calculator.axis, method='exact'),
                prepared.clustered_reference, calculator.random_reference, strict=True):
            densities.append(dict(build=build, replicate=replicate, distance=float(axis),
                                  observed=float(observed), two_camp_reference=float(clustered),
                                  random_reference=float(random)))
        change = np.max(np.abs(np.diff(opinions, axis=0)), axis=1)
        last_rewire = max((i for i, events in enumerate(rewires, 1) if events), default=0)
        maximum_late_drift = float(np.max(np.abs(opinions[-1]-opinions[max(0, stop-1000)])))
        summaries.append(dict(**row, modes=json.dumps(modes), mode_masses=json.dumps(masses),
                              confidence_components=len(groups),
                              cross_component_edges=sum(labels[u] != labels[v] for u, v in graph.edges),
                              first_three_mode_snapshot=first_three, last_rewire_step=last_rewire,
                              last_1000_max_one_step_change=float(change[-1000:].max()),
                              last_1000_max_agent_net_change=maximum_late_drift,
                              last_61_max_one_step_change=float(change[-61:].max()),
                              last_1000_rewires=sum(map(len, rewires[-1000:])),
                              pathway_observed_area=area, pathway_completion=completion,
                              pathway_by_parts=by_parts))
        stride = np.unique(np.r_[np.arange(0, stop+1, 32), stop]).astype(int)
        bundles[label+'_steps'], bundles[label+'_opinions'] = stride, opinions[stride]
        bundles[label+'_curve'] = curves[['step', 'ip', 'ih', 'is_index']].to_numpy()
        print(f'authenticated and reviewed {label}: modes={len(modes)}, stop={stop}', flush=True)
    review = pd.DataFrame(summaries)
    if review.groupby('replicate').initial_physical_sha256.nunique().max() != 1:
        raise ValueError('physical pairing failed')
    if review[review.build.isin(('pre_fix', 'current'))].groupby('replicate').initial_rng_sha256.nunique().max() != 1:
        raise ValueError('modern initial RNG pairing failed')
    frequency = []
    for build in BUILDS:
        subset = review[review.build == build]
        n, k = len(subset), int((subset.opinion_peak_count >= 3).sum())
        frequency.append(dict(build=build, n=n, three_or_more=k, fraction=k/n,
                              exact95_lo=float(beta.ppf(.025, k, n-k+1)) if k else 0.,
                              exact95_hi=float(beta.ppf(.975, k+1, n-k)) if k < n else 1.))
    contrasts = []
    for other in ('march', 'pre_fix'):
        for metric in ('ip', 'is_index', 'ih', 'iw', 'opinion_variance', 'rewires', 'triads'):
            pivot = review.pivot(index='replicate', columns='build', values=metric)
            contrasts.append(dict(left=other, right='current', metric=metric,
                                  **asdict(student_t_mean_interval((pivot.current-pivot[other]).to_numpy()))))
    nearby = runs[(runs.alpha == CELL['alpha']) & (runs.q == CELL['q'])].copy()
    neighborhood = nearby.groupby(['build', 'setting', 'p']).agg(
        n=('task', 'size'), mean_ip=('ip', 'mean'), mean_iw=('iw', 'mean'),
        three_mode_count=('opinion_peak_count', lambda v: int((v >= 3).sum())),
        capped=('stop_reason', lambda v: int((v == 'max_steps').sum()))).reset_index()
    tables = dict(runs=review, snapshots=pd.DataFrame(snapshots), confidence_components=pd.DataFrame(components),
                  endpoint_opinions=pd.DataFrame(nodes), numerical=pd.DataFrame(numerical),
                  measurement_sampling=pd.DataFrame(sampling), distance_densities=pd.DataFrame(densities),
                  mode_frequency=pd.DataFrame(frequency), contrasts=pd.DataFrame(contrasts),
                  neighborhood=neighborhood,
                  first_divergence=divergence[np.logical_and.reduce([divergence[k] == v for k, v in CELL.items()])],
                  archived_cell=_archived(archived_databases, base=output), **_main_scan_context(dataset))
    _export(output, tables)
    np.savez_compressed(output/'sampled_histories.npz', **bundles)
    atomic_json(output/'verification.json', dict(
        state='complete', created_at_utc=datetime.now(timezone.utc).isoformat(), cell=CELL,
        dataset=portable_path(dataset, base=output), study_sha256=sha(dataset/'study.json'),
        analysis_sha256=sha(dataset/'analysis.sqlite'), collector_sha256=sha(Path(__file__)),
        authenticated_runs=authenticated,
        archived_statistics={portable_path(p, base=output): sha(p) for p in archived_databases},
        measurement_seeds=list(range(20)), independent_blocks=8,
        snapshot_cadence=500, history_plot_cadence=32,
        notes='All saved updates validated; each endpoint recomputed. No simulation or canonical source modified.'))


def render(output):
    with RowTables(output/'summary.sqlite', readonly=True) as database:
        runs = pd.DataFrame(database.rows('runs'))
        snapshots = pd.DataFrame(database.rows('snapshots'))
        nodes = pd.DataFrame(database.rows('endpoint_opinions'))
        density = pd.DataFrame(database.rows('distance_densities'))
        sampling = pd.DataFrame(database.rows('measurement_sampling'))
    setup_paper_params()
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9})
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for build in BUILDS:
        part = runs[runs.build == build].sort_values('replicate')
        axes[0].plot(part.replicate, part.ip, 'o-', label=NAMES[build], color=COLORS[build])
        axes[1].plot(part.replicate, part.opinion_peak_count, 'o-', color=COLORS[build])
    axes[0].axhline(0, color='.7', lw=.6)
    axes[0].set(ylabel=r'Terminal $I_p$', title='All eight paired physical initial states')
    axes[1].set(ylabel='Terminal KDE modes', xlabel='Seed block (r00–r07)', yticks=[2, 3], xticks=range(8))
    axes[0].legend(ncol=3)
    fig.suptitle('α=0.01, q=0.1, p=0.5, Op6 | cap-reaching runs retained')
    save(fig, output/'paired_seeds')
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
    for replicate, ax in enumerate(axes.flat):
        for build in BUILDS:
            values = nodes[(nodes.build == build) & (nodes.replicate == replicate)].opinion.to_numpy()
            _, _, curve = _modes(values)
            ax.plot(GRID, curve, color=COLORS[build], label=NAMES[build])
        ax.set(title=f'r{replicate:02}', xlabel='Opinion', ylabel='KDE density', xlim=(-1, 1))
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Actual terminal opinion distributions | common KDE bandwidth rule, minimum 0.1')
    save(fig, output/'endpoint_opinion_distributions')
    with np.load(output/'sampled_histories.npz') as bundle:
        fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True, constrained_layout=True)
        for i, replicate in enumerate(FOCUS):
            order = np.argsort(bundle[f'current_r{replicate:02}_opinions'][-1], kind='stable')
            for j, build in enumerate(BUILDS):
                key = f'{build}_r{replicate:02}'
                steps, values = bundle[key+'_steps'], bundle[key+'_opinions'][:, order]
                image = axes[i, j].pcolormesh(steps, np.arange(500), values.T, cmap='coolwarm',
                                              vmin=-1, vmax=1, shading='nearest', rasterized=True)
                axes[i, j].set(title=f'r{replicate:02} | {NAMES[build]}',
                               xlabel='Completed step', ylabel='Same agents, current-terminal order')
        fig.colorbar(image, ax=axes, label='Opinion', shrink=.7)
        fig.suptitle('Affected seed blocks | same agent order across versions within each block')
        save(fig, output/'affected_opinion_histories')
        fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True, constrained_layout=True)
        for i, replicate in enumerate(FOCUS):
            for build in BUILDS:
                curve = bundle[f'{build}_r{replicate:02}_curve']
                for j, column, title in ((0, 1, r'$I_p$'), (1, 2, r'$I_h$')):
                    axes[i, j].plot(curve[:, 0], curve[:, column], color=COLORS[build], label=NAMES[build])
                    axes[i, j].set(title=f'r{replicate:02} | {title}', xlabel='Completed step', ylabel=title)
                sub = snapshots[(snapshots.build == build) & (snapshots.replicate == replicate)]
                axes[i, 2].step(sub.step, sub.modes, where='mid', color=COLORS[build])
                axes[i, 2].set(title=f'r{replicate:02} | KDE modes (500-step snapshots)',
                               xlabel='Completed step', ylabel='Modes', yticks=[1, 2, 3])
        axes[0, 0].legend(fontsize=8)
        save(fig, output/'affected_canonical_trajectories')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for replicate, ax in zip(FOCUS, axes, strict=True):
        sub = density[(density.build == 'current') & (density.replicate == replicate)]
        for column, title, style in [('observed', 'Observed distance density', '-'),
                                     ('two_camp_reference', 'Two-camp reference', '--'),
                                     ('random_reference', 'Random reference', ':')]:
            ax.plot(sub.distance, sub[column], style, label=title)
        row = runs[(runs.build == 'current') & (runs.replicate == replicate)].iloc[0]
        ax.set(title=f'r{replicate:02} | $I_p$={row.ip:.3f}', xlabel='Pairwise opinion distance', ylabel='Density')
    axes[0].legend(fontsize=8)
    fig.suptitle('Low I_p: three-camp distances disagree with a two-camp target | same-sample exact KDE')
    save(fig, output/'distance_reference_mismatch')
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    for i, build in enumerate(BUILDS):
        for replicate in range(8):
            sub = sampling[(sampling.build == build) & (sampling.replicate == replicate)].ip
            x = replicate+(i-1)*.23
            ax.vlines(x, sub.min(), sub.max(), color=COLORS[build], lw=2)
            actual = runs[(runs.build == build) & (runs.replicate == replicate)].ip.iloc[0]
            ax.plot(x, actual, 'o', color=COLORS[build], label=NAMES[build] if replicate == 0 else None)
    ax.set(xlabel='Seed block', ylabel=r'$I_p$', xticks=range(8),
           title='Fixed terminal opinions: ranges over 20 measurement subsample seeds; dots = recorded value')
    ax.legend(ncol=3)
    save(fig, output/'measurement_sampling_sensitivity')
    verification = _read_json(output/'verification.json')
    verification['renderer_sha256'] = sha(Path(__file__))
    verification['outputs'] = {p.name: sha(p) for p in sorted(output.iterdir())
                               if p.suffix in ('.png', '.pdf', '.csv', '.sqlite', '.npz')}
    atomic_json(output/'verification.json', verification)


def write_report(output):
    with RowTables(output/'summary.sqlite', readonly=True) as database:
        tables = {name: pd.DataFrame(database.rows(name)) for name in (
            'runs', 'snapshots', 'numerical', 'measurement_sampling', 'contrasts',
            'archived_cell', 'main_scan_pool', 'main_scan_contrasts', 'mode_frequency')}
    runs, snapshots = tables['runs'], tables['snapshots']
    verification = _read_json(output/'verification.json')
    current = runs[runs.build == 'current'].set_index('replicate')
    previous = runs[runs.build == 'pre_fix'].set_index('replicate')
    march = runs[runs.build == 'march'].set_index('replicate')
    contrast = tables['contrasts'].query("left == 'pre_fix' and metric == 'ip'").iloc[0]
    error = tables['numerical'].b4081_minus_exact.abs().max()
    lines = [
        '# Op6 异常格点复核', '',
        '复核对象：α=.01、q=.1、p=.5、OpinionM9、历史长度 6，N=500、ε=.45。使用已完成三版本实验的全部 8 个配对初态、24 条原始轨迹；没有启动新模拟，也没有延长或删除达到上限的运行。', '',
        '结论：较大的 I_p 个体差异对应三峰维持与两峰化的不同演化路径。它不是共识结果，也不是 KDE 分箱误差；现有终点仍受 20,000 步上限限制。RNG 路径差异是合理的可能来源，但本设计没有把随机路径变化与版本对结果分布的影响分离。历史频率的参照见下文读取的旧统计来源。', '',
        '## 逐种子结果', '',
        '| 种子块 | 三月重构 I_p | 修复前 I_p | 当前 I_p | 当前 KDE 峰数 | 当前停止步数 |',
        '|---|---:|---:|---:|---:|---:|']
    for replicate in range(8):
        row = current.loc[replicate]
        lines.append(f'| r{replicate:02} | {march.loc[replicate].ip:.6f} | {previous.loc[replicate].ip:.6f} | '
                     f'{row.ip:.6f} | {row.opinion_peak_count} | {row.stop_step} |')
    lines += ['',
        f'当前减修复前的平均 ΔI_p={contrast["mean"]:+.6f}，95% t 区间 [{contrast.lo:+.6f}, {contrast.hi:+.6f}]，n=8 个配对种子块。该格点为查看结果后选出的异常点，区间未作多重比较校正，不能用区间跨零证明等价。三个版本均有 7/8 条到达 20,000 步上限，只有 r02 按各自真实停止时间自然结束。', '',
        '[所有种子终点分布](endpoint_opinion_distributions.png) · [配对种子比较](paired_seeds.png) · [完整逐运行表](runs.csv)', '',
        '## 三峰的实际含义与有限时长', '',
        '| 当前运行 | 三个峰的位置 | KDE 谷底划分的三盆地人数比例 | ε 置信分量数 | 最后 1,000 步最大单人净变化 |',
        '|---|---|---|---:|---:|']
    for replicate in FOCUS:
        row = current.loc[replicate]
        positions = ', '.join(f'{v:+.3f}' for v in json.loads(row.modes))
        masses = ', '.join(f'{v:.1%}' for v in json.loads(row.mode_masses))
        lines.append(f'| r{replicate:02} | {positions} | {masses} | {row.confidence_components} | '
                     f'{row.last_1000_max_agent_net_change:.5f} |')
    lines += ['',
        '盆地人数按 KDE 相邻峰之间的谷底切分，只描述意见分布；它不等同于独立网络群体、持久密度核心或彼此不兼容的置信分量。置信分量按排序意见中大于 ε 的间隙切分。少量中间意见可把明显的密度峰连在同一置信分量内。r04/r05 的置信分量分别有 2 个，r07 仍只有 1 个。', '',
        '当前 r04/r05 从 500 步、r07 从 1,000 步起，在后续每个 500 步观测点一直保持三个峰。r07 的初始随机样本也有三个 KDE 峰、500 步时变为两个，因此不能把初始峰数当作形成持久意见群体的时间。两种旧构建在这三个种子块中也都经历三峰，之后转为两峰；下表给出终点峰数开始在剩余采样点上一直维持不变的首个观测点，时间分辨率为 500 步，不是精确合并时刻。', '',
        '| 种子块 | 三月重构维持两峰的首个观测点 | 修复前维持两峰的首个观测点 | 当前维持三峰的首个观测点 |',
        '|---|---:|---:|---:|']
    for replicate in FOCUS:
        times = []
        for build in BUILDS:
            part = snapshots[(snapshots.build == build) & (snapshots.replicate == replicate)].sort_values('step')
            final_mode = part.modes.iloc[-1]
            different = part[part.modes != final_mode].step
            after = int(different.max()) if len(different) else -1
            times.append(int(part[part.step > after].step.min()))
        lines.append(f'| r{replicate:02} | {times[0]} | {times[1]} | {times[2]} |')
    lines += ['',
        '当前这三条运行在最后 61 步内的最大单步意见变化仍为约 .0018–.0022，明显大于自然停止判据 1e-7。r05/r07 在最后 1,000 步内还分别有 4/1 次成功重连。r04 虽已无近期重连，意见仍在移动。终点三峰不能直接称为已经收敛的三个隔离群体；当前记录也不足以证明它们以后一定合并或一定保持。', '',
        '[受影响运行的意见历史](affected_opinion_histories.png) · [I_p/I_h 与峰数过程](affected_canonical_trajectories.png) · [采样快照](snapshots.csv) · [置信分量](confidence_components.csv)', '',
        '## 指标复核', '',
        f'24 条原始意见终点重新计算 I_p，与已保存测量在绝对误差 1e-12 内一致。同一样本下，B4081 与精确 KDE 的最大绝对差为 {error:.8g}；B8161 的误差更小。三个低值不是快速 KDE 引入的假象。', '',
        '| 当前运行 | 原记录 I_p | 同一终点、20 个指标抽样种子的 I_p 范围 |',
        '|---|---:|---:|']
    for replicate in FOCUS:
        values = tables['measurement_sampling'].query("build == 'current' and replicate == @replicate").ip
        lines.append(f'| r{replicate:02} | {current.loc[replicate].ip:.6f} | [{values.min():.6f}, {values.max():.6f}] |')
    lines += ['',
        '这 20 次只更换指标对同一固定终点的距离子样本种子，不更换模拟的随机过程。小幅指标抽样波动不能解释与旧版约 .9 的差距。I_p 的参考是两个等质量、内部一致的意见群体；三个意见峰产生的两两距离分布与该参考相差很大，可能得到接近零或负的 I_p。这里的低 I_p 不能解释为低意见离散度或共识。', '',
        '[距离分布与双极参考](distance_reference_mismatch.png) · [指标抽样敏感性](measurement_sampling_sensitivity.png) · [数值复算](numerical.csv)', '',
        'I_w 采用按时间顺序的有符号面积加终点补足：I_w=∫I_h dI_p+(1−I_p(T))I_h(T)。r04 当前版的观测面积为 −.093275、补足项为 1.094020，总和为 1.000745；修复前对应为 .945983、.055267，总和 1.001250。I_h 已接近 1 时，I_p 及补足项可以相互抵消。I_w 接近不表示最终峰数、意见分布或合并时间相同。分部积分恒等式与原始 I_w 在 1e-12 内相符。', '',
        '## 旧主扫描的同格点', '',
        '下表读取各数据库当前完整、非 stale 的 OpinionM9/历史 6 记录，保留来源和分析版本。它们是不同历史运行的描述性参照，没有与新实验共用认证初态或随机流。', '',
        '| 历史来源 | n | 三峰及以上 | 平均终点 I_p | 平均规范 I_w |',
        '|---|---:|---:|---:|---:|']
    archive = tables['archived_cell']
    if not archive.empty:
        part = archive[(archive.policy == 'OpinionM9') & (archive.history == 6)]
        for origin, group in part.groupby('origin'):
            lines.append(f'| {origin} | {len(group)} | {(group.peaks >= 3).sum()} | {group.ip.mean():.6f} | {group.iw.mean():.6f} |')
        lines += ['', f'合计 {(part.peaks >= 3).sum()}/{len(part)} 条三峰及以上。旧数据已经出现接近零或负的 I_p 和三峰终点。当前 3/8 不是一种历史数据从未出现的新类型。[逐条历史记录与分析身份](archived_cell.csv)。']
    lines += ['',
        '## RNG 差异能解释多少', '',
        '三月重构与现代两版的底层发生器都是 Go math/rand/v2 的 PCG。重要差异是三月版保留全局随机流、独立遍历流和原有私有发生器；现代版由根种子和用途名称经 SHA256 派生六个持久流。因此同一 root seed 并不产生逐决策相同的随机数。三月版与现代版在本格点所有 8 条配对运行中都从第 1 步开始出现意见和图差异，不能把这些逐条差异全部归于同分修复。三月遍历顺序的确定性重构本身也不能视为已恢复历史 Go map 顺序的分布。', '',
        '修复前与当前版的初始 RNG 状态则逐块相等，意见首次分歧发生于第 3–12 步。新选择及新增随机数消费会影响后续推荐流中的噪声和选择，长轨迹会逐渐失去逐决策配对。它说明固定种子下确有执行路径差异，不说明单条终点差就是版本对总体结果分布的效应；同时也不能把改变同分抽样规则产生的分布效应笼统消去为随机噪声。', '',
        '当前三峰频率 3/8 的精确二项 95% 区间约为 [8.5%,75.5%]；两个旧构建各自 0/8 的区间约为 [0%,36.9%]。旧构建共享初态及种子，不能把它们合并成 16 个独立旧初态。旧主扫描的频率只能提供历史支持，不能直接替代新的配对对照。', '',
        '若需要定量区分来源，最直接的补充是在这个格点交叉固定物理初态与多个独立过程种子，并保留每次的峰数、原始分布、合并时间和上限状态；如延长时长，应预先统一更长观察窗。比较版本间三峰概率/合并时间的分布，以及同一版本内部因过程种子而产生的波动。现有 8 块未做此方差分解，本次也没有运行这一新增实验。', '',
        '实现依据：现代 rng/rng.go 的 Pool/addDerivedStream/Stream；三月分支 reproseed/random.go 的 Seed/Snapshot/NodeIDs/permute；初态与首次分歧见本报告认证记录及 first_divergence.csv。', '',
        '## 对 main scan 的具体影响', '',
        '此前描述的“合并 Opinion 的 ΔI_p≈−.13”只合并 p=.5 下的 Op0/2/6，不是现有主图热图的数值。实际主图画的是跨 p 与历史长度汇总的 I_w，以及单峰终点条件下的 TV(I_p)。采用相同汇总方式，审计该 α/q 的每个版本有 96 条 Opinion 轨迹：', '',
        '| 构建 | n | 平均 I_w | 单峰 TV 样本数 | 单峰平均 TV(I_p) |',
        '|---|---:|---:|---:|---:|']
    for row in tables['main_scan_pool'].itertuples(index=False):
        lines.append(f'| {NAMES[row.build]} | {row.n} | {row.mean_iw:.9f} | {row.single_peak_n} | {row.single_peak_mean_tv:.6f} |')
    effect = tables['main_scan_contrasts'].query("scope == 'all_p_and_opinion_histories'").iloc[0]
    lines += ['',
        f'该汇总当前减修复前 ΔI_w={effect["mean"]:+.8g}，按 8 个种子块计算的 95% t 区间为 [{effect.lo:+.8g},{effect.hi:+.8g}]。现代两版的单峰入选记录相同，TV(I_p) 均值差为 0；受影响三条运行在修复前是两峰、当前是三峰，均不属于这个单峰条件面板。它们也没有改变“单峰/多峰”的二分标签，但确实改变了多峰组成及其持续时间。', '',
        '该 Op6 格点贡献了全审计 I_p 差值总和的约 67%。诊断性地去除该点后，其余格点按种子块平均的 ΔI_p≈−.00196，95% t 区间约 [−.00723,+.00332]。这只是定位差异来源的事后计算；所有正式结果继续包含该点，不能据此删除异常或宣称全网格等价。', '',
        '这次复核没有给出整体重跑 main scan 的充分证据，支持优先保留现有主扫描、记录此处的有限时长与多极指标局限。它不能证明所有未抽样格点都不受影响，也没有认证三月代表提交为 data3 的生产构建。[实际汇总方式的比较](main_scan_contrasts.csv) · [同 α/q 邻近 p 与历史长度](neighborhood.csv)。', '',
        '## 复现与产物', '',
        f'认证了 {len(runs)} 条运行、{int(runs.stop_step.sum()):,} 次实际更新的记录与重连账本，逐个复算意见终点；物理初态逐块相同，现代初始 RNG 逐块相同。所有图保留真实符号、真实停止位置以及达到上限的结果。', '',
        '[图件画廊](index.html) · [认证与产物哈希](verification.json) · [SQLite 派生表](summary.sqlite)。CSV 是 SQLite 表的导出副本；sampled_histories.npz 只供固定 32 步网格的历史图使用，不取代原始每步记录或规范自适应轨迹。', '',
        '复现代码位于 model 仓库 experiments/paper/validation/simulator_audit/figures/anomaly.py，命令见该实验 README。原始模拟来源及指标实现未修改，本次代码与文档未提交。', '']
    (output/'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8', newline='\n')
    cards = []
    for path in sorted(output.glob('*.png')):
        cards.append(f'<article><a href="{path.stem}.pdf"><img src="{path.name}" alt="{path.stem}"></a><p>{path.stem}</p></article>')
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Op6 格点复核</title>'
            '<style>body{font:16px/1.6 sans-serif;background:#f4f6f8;margin:30px;color:#182332}'
            '.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(450px,1fr));gap:20px}'
            'article{background:white;padding:15px;border:1px solid #ddd}img{width:100%;height:360px;object-fit:contain}</style>'
            '<h1>Op6 异常格点复核</h1><p>α=.01，q=.1，p=.5；三版本、8 个种子块、24 条原始运行。</p>'
            '<p><a href="RESULTS.md">详细结论、原始表和 RNG 讨论</a></p><div class="grid">'
            +''.join(cards)+'</div></html>')
    (output/'index.html').write_text(page, encoding='utf-8', newline='\n')
    verification['reporter_sha256'] = sha(Path(__file__))
    verification['outputs'].update({name: sha(output/name) for name in ('RESULTS.md', 'index.html')})
    atomic_json(output/'verification.json', verification)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--archived-statistics', type=Path, action='append', default=[])
    parser.add_argument('--render-only', action='store_true', help='Authenticate an existing review and redraw its figures.')
    args = parser.parse_args(argv)
    dataset, output = resolve_path(args.dataset, base=Path.cwd()), args.output.resolve()
    if args.render_only:
        verification = _read_json(output/'verification.json')
        if (sha(dataset/'analysis.sqlite') != verification['analysis_sha256']
                or sha(dataset/'study.json') != verification['study_sha256']):
            raise ValueError('the review belongs to another dataset')
        for name, expected in verification['outputs'].items():
            if sha(output/name) != expected:
                raise ValueError(f'changed review output: {name}')
    else:
        collect(dataset, output, [resolve_path(p, base=Path.cwd()) for p in args.archived_statistics])
    render(output)
    write_report(output)


if __name__ == '__main__':
    main()
