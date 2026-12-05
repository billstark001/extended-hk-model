"""Measure native P/E on a complete explicit subset of the new main scan."""

import argparse
from pathlib import Path

from common.experiments.plans import freeze_manifest
from common.io.json import atomic_json, read_json
from common.io.references import portable_path, resolve_path
from common.runtime.concurrency import parse_concurrency, validate_concurrency
from experiments.paper.main_scan.smoke import POINTS, smoke_plan
from experiments.paper.validation.pathway_metrics import report, study


def selection(origin, analysis_id):
    tasks = [task for task in smoke_plan().tasks
             if task.coordinates.repost == .1 and task.metadata.PostRetainCount == 0]
    return dict(schema=1, scope='bounded workflow verification',
        design=dict(analysis_id=analysis_id, alpha_axis=sorted({alpha for alpha, _ in POINTS}),
            q_axis=sorted({q for _, q in POINTS}), p_axis=[.1],
            algorithms=['OpinionM9', 'StructureM9'], post_retain_count=0,
            pe_observation_interval=16, reference_pe_thresholds=dict(P=.4, E=.1),
            cells=[dict(alpha=alpha, q=q, p=.1) for alpha, q in POINTS]),
        tasks=[dict(origin=origin, name=task.id) for task in tasks])


def run(main_scan, output, probe, *, concurrency=3, observations=None):
    validate_concurrency(concurrency)
    main_scan, output = Path(main_scan).resolve(), Path(output).resolve()
    source = read_json(main_scan / 'verification.json')
    if source['state'] != 'complete':
        raise ValueError('pathway validation requires the completed main-scan smoke')
    chosen = selection(source['origin'], source['analysis_id'])
    freeze_manifest(output / 'input-selection.json', chosen)
    study.prepare(output / 'study', [resolve_path(source['primary_database'], base=main_scan)], source['analysis_id'],
        output / 'input-selection.json', observations or output / 'observations.sqlite', probe, expected_runs=6)
    measured = study.collect(output / 'study', resume=True, concurrency=concurrency)
    if measured['state'] != 'complete':
        raise RuntimeError(f'P/E smoke incomplete: {measured}')
    result = report.analyze(output / 'study', output / 'report')
    receipt = dict(scope='bounded workflow verification', state='complete', selected=6,
        observations=measured['observations'], report=dict(result,
            analysis_database=portable_path(result['analysis_database'], base=output),
            output=portable_path(result['output'], base=output)))
    atomic_json(output / 'verification.json', receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-scan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--concurrency', type=parse_concurrency, default=3)
    parser.add_argument('--observations', type=Path, help='Explicit authenticated measurement database to reuse.')
    args = parser.parse_args(argv)
    return run(args.main_scan, args.output, args.probe, concurrency=args.concurrency, observations=args.observations)


if __name__ == '__main__':
    main()
