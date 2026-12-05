"""Three native simulator versions, shared fixtures and original per-run timings."""
from __future__ import annotations

import argparse
import platform
import time
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

from common.experiments.execution import TaskAdapter, execute_tasks
from common.experiments.lifecycle import TaskJournal, session_lock
from common.experiments.plans import freeze_manifest
from common.io.atomic import atomic_path
from common.io.json import atomic_json, canonical, fingerprint, read_json, sha
from common.io.references import portable_path, resolve_path
from common.runtime.concurrency import parse_concurrency, validate_concurrency
from common.storage.tables import RowTables
from experiments.paper.validation.simulator_audit import analysis, design, runtime


def study_identity(manifest):
    """Compare declared study science without build execution locations."""
    result = dict(manifest)
    result["builds"] = {name: {key: (runtime.build_identity(value) if key == "inputs" else value)
        for key, value in build.items() if key != "binary"}
        for name, build in manifest["builds"].items()}
    return result


def freeze_study(path, candidate):
    if path.exists():
        saved = read_json(path)
        if canonical(study_identity(saved)) != canonical(study_identity(candidate)):
            raise ValueError("study binding or scientific configuration changed; use a new run")
        return saved
    freeze_manifest(path, candidate)
    return candidate


def run(output, sources, *, concurrency=1, replicates=8, max_steps=20000, points=design.POINTS,
        reposts=design.REPOSTS, node_count=500, expected_degree=15, scope='full'):
    validate_concurrency(concurrency)
    if set(sources) != set(design.BUILDS):
        raise ValueError('exactly march, pre_fix and current sources required')
    output = Path(output).resolve()
    selected = design.tasks(replicates=replicates, max_steps=max_steps, points=points, reposts=reposts)
    fixtures = {r: design.fixture(r, node_count=node_count, expected_degree=expected_degree) for r in range(replicates)}
    with session_lock(output/'runtime'):
        bindings = {name: runtime.build(source, output/'runtime'/name, march=name=='march')
                    for name, source in sources.items()}
        for repeat, fixture in fixtures.items():
            freeze_manifest(output/'fixtures'/f'r{repeat:02}.json', fixture)
        measurement = dict(analysis.measurement_binding(),native_pathway_binary_sha256=bindings['current']['binary_sha256'])
        manifest = dict(schema=2, scope=scope, tasks=[asdict(t) for t in selected],
            builds={name: dict(binding, binary=portable_path(binding["binary"], base=output),
                inputs=dict(binding["inputs"], source=portable_path(resolve_path(binding["inputs"]["source"],
                    base=output/"runtime"/name), base=output))) for name, binding in bindings.items()},
            measurement=measurement,
            study_sources={p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
            fixtures={str(r): fingerprint(f) for r, f in fixtures.items()},
            recording='every-update float64 opinions and exact successful rewiring ledger',
            parameters=dict(nodes=node_count, expected_initial_outdegree=expected_degree, epsilon=.45,
                recsys_count=10, noise_std=.1, mix_rate=.1, use_cache=True),
            stopping=dict(max_steps=max_steps, stable_rounds=61, max_opinion_change_less_than=1e-7, rewires_less_than=1),
            timing=dict(concurrency=concurrency, native_gomaxprocs=1, mode='serial_execution' if concurrency==1 else 'concurrent_campaign_execution',
                        platform=platform.platform(), machine=platform.machine(), processor=platform.processor(),
                        interpretation='run timings; no prespecified scientific equivalence or speedup threshold'))
        manifest = freeze_study(output/'study.json', manifest)
        journal = TaskJournal(output/'runtime')
        jobs = [(task, name) for task in selected for name in design.BUILDS]

        def directory(job):
            return output/'runs'/job[0].id/job[1]

        def identity(job):
            task, name = job
            request = task.request(fixtures[task.replicate])
            return dict(request=request, binary_sha256=bindings[name]['binary_sha256'], measurement=measurement)

        def cached(job):
            folder = directory(job)
            receipt = folder/'receipt.json'
            if not receipt.is_file():
                return False
            saved = read_json(receipt)
            if saved['binding_sha256'] != fingerprint(identity(job)):
                raise ValueError('run binding changed; use a new study directory')
            return all((folder/name).is_file() and sha(folder/name)==digest for name,digest in saved['files'].items())

        def execute(job):
            task, name = job
            folder = directory(job)
            folder.mkdir(parents=True, exist_ok=True)
            bound = identity(job)
            freeze_manifest(folder/'request.json', bound['request'])
            wall = runtime.execute(bindings[name]['binary'], bound['request'], folder/'history.jsonl.gz')
            started = time.perf_counter()
            measured = analysis.measure(folder/'history.jsonl.gz', bound['request'], bindings['current']['binary'])
            measured['summary'].update(wall_seconds=wall, measurement_seconds=time.perf_counter()-started,
                wall_seconds_per_step=wall/measured['summary']['stop_step'])
            atomic_json(folder/'measurements.json', measured)
            return dict(binding_sha256=fingerprint(bound),
                        files={f:sha(folder/f) for f in ('request.json','history.jsonl.gz','measurements.json')})

        def persist(job, result):
            atomic_json(directory(job)/'receipt.json', result)

        adapter = TaskAdapter(lambda job: job[0].id+'/'+job[1], cached, execute, persist)
        execute_tasks(jobs, adapter, concurrency=concurrency, journal=journal, raise_failures=True)
        finished = journal.finish([task.id+'/'+name for task,name in jobs])
        if finished.completed != len(jobs):
            raise RuntimeError('three-version audit incomplete')
        rows, trajectories, degrees, differences, divergences = [], [], [], [], []
        metrics = ('ip','is_index','ih','iw','active_step','opinion_peak_count','opinion_variance',
                   'rewires','triads','outdegree_mean','outdegree_std','indegree_std','separation','excess_concordance')
        for task in selected:
            group = {}
            for name in design.BUILDS:
                measured = read_json(directory((task,name))/'measurements.json')
                common = dict(task=task.id, build=name, alpha=task.alpha, q=task.q, p=task.p,
                              setting=task.setting, replicate=task.replicate)
                row = dict(common, **measured['summary'])
                rows.append(row)
                group[name] = row
                trajectories.extend(dict(common, **r) for r in measured['trajectories'])
                degrees.extend(dict(common, **r) for r in measured['degrees'])
            if len({row['initial_physical_sha256'] for row in group.values()}) != 1:
                raise ValueError('actual physical initialization differs between simulator versions: '+task.id)
            if group['pre_fix']['initial_rng_sha256'] != group['current']['initial_rng_sha256']:
                raise ValueError('pre-fix/current actual RNG states differ: '+task.id)
            for left,right in combinations(design.BUILDS,2):
                divergences.append(dict(task=task.id,alpha=task.alpha,q=task.q,p=task.p,setting=task.setting,
                    replicate=task.replicate,left=left,right=right,**analysis.first_divergence(
                        directory((task,left))/'history.jsonl.gz',directory((task,right))/'history.jsonl.gz',
                        group[left]['stop_step'],group[right]['stop_step'])))
                for metric in metrics:
                    a,b = group[left][metric],group[right][metric]
                    differences.append(dict(task=task.id,alpha=task.alpha,q=task.q,p=task.p,setting=task.setting,
                        replicate=task.replicate,left=left,right=right,metric=metric,
                        difference=b-a if a is not None and b is not None else None))
        tables = dict(runs=rows, trajectories=trajectories, degrees=degrees, paired_differences=differences,first_divergence=divergences,
                      timing_by_build=analysis.timing_summary(rows), timing_by_cell=analysis.timing_summary(rows,by_cell=True),
                      build_timing=[dict(build=name,build_seconds=binding['build_seconds']) for name,binding in bindings.items()])
        (output/'tables').mkdir(parents=True,exist_ok=True)
        with atomic_path(output/'analysis.sqlite') as temporary:
            with RowTables(temporary) as db:
                for name,values in tables.items():
                    db.append(name,values)
                for name in ('runs','paired_differences','first_divergence','timing_by_build','timing_by_cell','build_timing'):
                    db.export_csv(name,output/'tables'/(name+'.csv'))
        result = dict(state='complete', schema=2, scope=scope, trajectories=len(jobs), common_physical_groups=len(selected),
            max_steps=max_steps, natural_stop=True, analysis_sha256=sha(output/'analysis.sqlite'),
            physical_pairing='all versions: actual graph/opinions/posts/counters/sums; modern pair: actual RNG; March RNG separately certified',
            timing_mode=manifest['timing']['mode'])
        atomic_json(output/'verification.json', result)
        (output/'README.md').write_text(
            '# Three-version simulator audit\n\n'
            f'{len(jobs)} trajectories complete; cap {max_steps}, or natural stop.\n\n'
            'study.json freezes actual source/patch/binary, fixtures, protocol and machine. '
            'March is a reconstructed historical representative, not an authenticated data3 producer.\n\n'
            'tables/runs.csv retains original per-run wall/native/model and measurement times. '
            'timing_by_build.csv and timing_by_cell.csv contain means, sample SD, counts and step-normalized times. '
            'build_timing.csv is separate. Cached executions preserve original times. '
            'Different natural stopping times make total runtime alone unsuitable as a speed benchmark.\n\n'
            'Every completed update is retained in gzip histories. I_w uses the canonical adaptive '
            'B4081 metric core with endpoint completion. P/E are endpoint measurements by the current '
            'native observable; no first-passage claim is made. No effect-size or equivalence gate is imposed.\n',encoding='utf-8')
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    for name in ('march','pre-fix','current'):
        parser.add_argument('--'+name+'-source',type=Path)
    parser.add_argument('--concurrency',type=parse_concurrency,default=1)
    parser.add_argument('--replicates',type=int)
    parser.add_argument('--max-steps',type=int,default=20000)
    parser.add_argument('--pilot',action='store_true',help='(.05,.05), first four initialization blocks; all p/settings')
    parser.add_argument('--smoke',action='store_true',help='one block, (.05,.05), p=.1, all settings, sixteen updates')
    parser.add_argument('--plan-only',action='store_true')
    args = parser.parse_args(argv)
    if args.pilot and args.smoke:
        parser.error('select pilot or smoke')
    replicates = 1 if args.smoke else (args.replicates if args.replicates is not None else (4 if args.pilot else 8))
    points = ((.05,.05),) if args.pilot or args.smoke else design.POINTS
    reposts = (.1,) if args.smoke else design.REPOSTS
    maximum = 16 if args.smoke else args.max_steps
    selected = design.tasks(replicates=replicates,max_steps=maximum,points=points,reposts=reposts)
    if args.plan_only:
        from common.io.json import canonical
        print(canonical(dict(schema=2,tasks=selected,builds=design.BUILDS,trajectories=len(selected)*3,natural_stop=True)))
        return
    if args.output is None or any(source is None for source in (args.march_source,args.pre_fix_source,args.current_source)):
        parser.error('--output and all three source directories required')
    return run(args.output,dict(march=args.march_source,pre_fix=args.pre_fix_source,current=args.current_source),
               concurrency=args.concurrency,replicates=replicates,max_steps=maximum,points=points,reposts=reposts,
               scope='smoke' if args.smoke else ('pilot' if args.pilot else 'full'))


if __name__ == '__main__':
    main()
