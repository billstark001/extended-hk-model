"""Run an explicit bounded main-scan cohort through generation and rendering."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from common.experiments.plans import freeze_manifest
from common.io.json import atomic_json
from common.io.references import portable_path
from common.runtime.concurrency import parse_concurrency, validate_concurrency
from ehk.domain import RANKED_TIE_RULE, OriginalProtocol, Plan
from ehk.micro.original import run_simulations
from experiments.paper.main_scan import design

POINTS = ((.03, .10), (.05, .05), (.10, .03))
SEED_NAMESPACE = 'ehk-paper-recalculation-v1'


def smoke_plan(*, horizon=2048, seed_namespace=SEED_NAMESPACE):
    if type(horizon) is not int or horizon < 16:
        raise ValueError('smoke horizon must be an integer of at least 16 steps')
    tasks = tuple(replace(task, metadata=replace(task.metadata, MaxSimulationStep=horizon))
                  for task in design.execution_tasks(seed_namespace=seed_namespace)
                  if task.coordinates.replicate == 0
                  and (task.coordinates.influence, task.coordinates.rewiring) in POINTS)
    return Plan(schema=3, study='paper', profile='main_scan',
                protocol=OriginalProtocol(seed_namespace=seed_namespace, rng='ehk-independent-pcg-v1',
                    axes=design.AXES, legacy_unique_names=True, ranked_tie_rule=RANKED_TIE_RULE), tasks=tasks)


def run(directory, binary, *, concurrency=4, horizon=2048):
    validate_concurrency(concurrency)
    from experiments.paper.analysis_designs import run_mode
    from experiments.paper.main_scan.plot import main as plot
    from experiments.paper.main_scan.plot_trajectories import main as trajectories

    directory = Path(directory).resolve()
    plan = smoke_plan(horizon=horizon)
    freeze_manifest(directory / 'selection.json', dict(schema=1, scope='bounded workflow verification',
        parameter_points=POINTS, replicate=0, horizon=horizon, node_count=500, expected_runs=len(plan.tasks),
        tasks=[task.id for task in plan.tasks], full_scan_size=12288))
    generated = run_simulations(plan, directory / 'raw', binary, concurrency)
    if generated.state != 'complete':
        raise RuntimeError(f'main-scan generation incomplete: {generated.state}')
    measured = run_mode('gradation', None, concurrency, raw_root=directory / 'raw', origin='main-scan-smoke-20261201',
        database=directory / 'statistics/stats-v3.sqlite', metadata_source='record',
        task_names=[task.id for task in plan.tasks])
    if measured.state != 'complete':
        raise RuntimeError(f'main-scan measurement incomplete: {measured.state}')
    options = ['--database', str(directory / 'statistics/stats-v3.sqlite'), '--origin', 'main-scan-smoke-20261201',
               '--analysis-id', measured.analysis_id, '--output', str(directory / 'rendered')]
    plot([*options, '--history-scope', 'original-design'])
    trajectories(options)
    receipt = dict(schema=1, state='complete', scope='bounded workflow verification',
        runs=len(plan.tasks), horizon=horizon, analysis_id=measured.analysis_id,
        primary_database=portable_path(directory / 'statistics/stats-v3.sqlite', base=directory), origin='main-scan-smoke-20261201',
        raw_root='raw', figures=sorted(p.relative_to(directory).as_posix()
            for p in (directory / 'rendered').rglob('*') if p.suffix in ('.pdf', '.png', '.svg')))
    if not receipt['figures']:
        raise RuntimeError('main-scan renderers produced no figures')
    atomic_json(directory / 'verification.json', receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--smp-binary', type=Path, required=True)
    parser.add_argument('--concurrency', type=parse_concurrency, default=4)
    parser.add_argument('--horizon', type=int, default=2048)
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error('--concurrency must be positive')
    return run(args.directory, args.smp_binary, concurrency=args.concurrency, horizon=args.horizon)


if __name__ == '__main__':
    main()
