"""The one command interface for fixed six-point bridge dynamics."""
from __future__ import annotations

from common.runtime.concurrency import parse_concurrency

import argparse
import json
import os
from pathlib import Path


def main(argv=None) -> int:
    from experiments.paper.reposting.natural_evolution.design import DEFAULT_DATASET, PRIMARY_NAMESPACE, DESIGNS

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    prepare_parser = commands.add_parser('prepare', help='Freeze selection and authenticate metadata; no collection')
    prepare_parser.add_argument('--study', type=Path, required=True)
    prepare_parser.add_argument('--profile', choices=DESIGNS.names, default='six_point')
    prepare_parser.add_argument('--dataset', default=DEFAULT_DATASET, help='Source batch label; default: data2')
    source_paths = prepare_parser.add_mutually_exclusive_group(required=True)
    source_paths.add_argument('--data-root', type=Path,
                              help='Archive parent; runs are under <data-root>/<dataset>/run')
    source_paths.add_argument('--run-root', type=Path, help='Directory directly containing saved runs')
    prepare_parser.add_argument('--primary-database', type=Path, required=True)
    prepare_parser.add_argument('--analysis-id', required=True)
    prepare_parser.add_argument('--source-origin', help='Exact primary-record origin; default: original-<dataset>')
    prepare_parser.add_argument('--primary-namespace', default=PRIMARY_NAMESPACE,
                                help='Primary document namespace; completed pathway protocol is still required')
    prepare_parser.add_argument('--micro-root', type=Path, default=Path(__file__).resolve().parents[5] / 'social-media-models')
    prepare_parser.add_argument('--probe', type=Path)
    prepare_parser.add_argument('--stop-at-contact', action='store_true', help='Separate sensitivity protocol; default is marker only')
    collect_parser = commands.add_parser('collect', help='Explicitly measure saved records')
    collect_parser.add_argument('--study', type=Path, required=True)
    collect_parser.add_argument('--concurrency', type=parse_concurrency, default=4)
    collect_parser.add_argument('--resume', action='store_true')
    collect_parser.add_argument('--skip-unavailable', action='store_true', help='Acknowledge only frozen preparation failures as unavailable; never replace them')
    collect_parser.add_argument('--limit', type=int, help='Measure at most N missing/retryable tasks; resume advances to the next batch')
    status_parser = commands.add_parser('status')
    status_parser.add_argument('--study', type=Path, required=True)
    status_parser.add_argument('--verify-sources', action='store_true')
    status_parser.add_argument('--verify-payloads', action='store_true', help='Also hash all completed SQLite payloads')
    analyze_parser = commands.add_parser('analyze', help='Derive tables from completed collection; no source reads')
    analyze_parser.add_argument('--study', type=Path, required=True)
    analyze_parser.add_argument('--output', type=Path, required=True)
    analyze_parser.add_argument('--preliminary', action='store_true')
    analyze_parser.add_argument('--allow-unavailable', action='store_true', help='Allow only acknowledged frozen source exclusions; other missing runs remain errors')
    analyze_parser.add_argument('--reuse-statistics', type=Path, help='Validate and copy complete per-run statistics from an existing analysis into a new output; skip per-run estimation')
    plot_parser = commands.add_parser('plot', help='Render authenticated portable analysis tables only')
    plot_parser.add_argument('--analysis', type=Path, required=True)
    plot_parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == 'prepare':
        from experiments.paper.reposting.natural_evolution.study import prepare
        manifest = prepare(args.study, data_root=args.data_root, primary_database=args.primary_database,
                           analysis_id=args.analysis_id, micro_root=args.micro_root, binary=args.probe,
                           profile=args.profile, stop_at_contact=args.stop_at_contact, dataset=args.dataset,
                           run_root=args.run_root, source_origin=args.source_origin, primary_namespace=args.primary_namespace)
        result = dict(study_id=manifest['study_id'], planned=len(manifest['tasks']),
                      source_selection=manifest.get('source_selection'),
                      unauthenticated=sum(t.get('preparation_status') == 'failed' for t in manifest['tasks']))
    elif args.action == 'collect':
        from experiments.paper.reposting.natural_evolution.study import collect
        result = collect(args.study, concurrency=args.concurrency, resume=args.resume, limit=args.limit,
                         skip_unavailable=args.skip_unavailable)
    elif args.action == 'status':
        from experiments.paper.reposting.natural_evolution.study import status
        result = status(args.study, verify_source=args.verify_sources, verify_payloads=args.verify_payloads)
    elif args.action == 'analyze':
        from experiments.paper.reposting.natural_evolution.analysis import analyze
        result = analyze(args.study, args.output, preliminary=args.preliminary, allow_unavailable=args.allow_unavailable,
                         reuse_statistics=args.reuse_statistics)
    else:
        from experiments.paper.reposting.natural_evolution.figures import render
        result = render(args.analysis, args.output)
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 2 if result.get('unauthenticated', 0) else 0


if __name__ == '__main__':
    from common.runtime.environment import runtime_environment

    # Resource limits belong to this command's process, never a caller of main().
    # Rewriting unchanged empty values through os.environ removes them from the
    # native environment on Windows (including Git's declared config values).
    for key, value in runtime_environment().items():
        if os.environ.get(key) != value:
            os.environ[key] = value
    raise SystemExit(main())
