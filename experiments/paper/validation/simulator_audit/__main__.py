"""Run old/corrected dynamics and bounded native ID-permutation checks."""
from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass
import json
from pathlib import Path
import subprocess

import numpy as np

from common.experiments.execution import TaskAdapter, execute_tasks
from common.experiments.lifecycle import TaskJournal, session_lock
from common.experiments.plans import freeze_manifest
from common.io.json import atomic_json, fingerprint, read_json, sha
from common.runtime.environment import runtime_environment
from common.runtime.go import source_manifest
from common.storage.tables import write_tables
from ehk.domain import ArmObservation, parse_dataclass
from ehk.micro import paired
from ehk.micro.observables import get_triads_stats
from experiments.paper.comparison_protocol import observation_steps
from experiments.paper.validation.simulator_audit.design import POINTS, tasks


def normalize(value):
    if is_dataclass(value):
        return {item.name: normalize(getattr(value, item.name)) for item in fields(value) if not item.name.startswith('_')}
    if isinstance(value, bytes):
        return {'bytes': value.hex()}
    if isinstance(value, dict):
        return {repr(key): normalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]
    return value


def initial_identity(snapshot):
    state = snapshot.data
    if not state.RNGStates:
        raise ValueError('initial snapshot lacks the actual RNG stream states')
    return fingerprint(normalize(dict(step=state.CurStep, graph=state.Graph, opinions=state.Opinions,
        posts=state.Posts, counters=state.AgentNumbers, sums=state.AgentOpinionSums, rng=state.RNGStates)))


def permutation_audit(source, output, *, corrected):
    source, output = Path(source).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    native = Path(__file__).parent / 'native'
    inputs = dict(source=str(source), source_sha256=fingerprint(source_manifest(source)),
                  test_sha256=sha(native / 'permutation_test.go'), corrected=corrected)
    freeze_manifest(output / 'inputs.json', inputs)
    modfile = output / 'go.mod'
    modfile.write_text((native / 'go.mod').read_text() + '\nreplace smp => ' + json.dumps(str(source)) + '\n')
    env = runtime_environment()
    env['EHK_RANKED_AUDIT_OUTPUT'] = str(output)
    subprocess.run(['go', 'mod', 'tidy', '-modfile', str(modfile)], cwd=native, env=env, check=True, capture_output=True)
    result = subprocess.run(['go', 'test', '-modfile', str(modfile), '-count=1', '-json', '-run', '^TestIDPermutationUniformity$', '.'],
                            cwd=native, env=env, text=True, capture_output=True)
    (output / 'go-test.jsonl').write_text(result.stdout, encoding='utf-8')
    (output / 'go-test.stderr').write_text(result.stderr, encoding='utf-8')
    if corrected and result.returncode:
        raise RuntimeError('corrected ID-permutation audit failed; inspect ' + str(output))
    evidence = output / 'id-permutation.json'
    if not evidence.is_file() or len(read_json(evidence)) != 9:
        raise RuntimeError('ID-permutation test did not execute all nine configurations')
    if not corrected and (result.returncode == 0 or 'nonuniform tied selection' not in result.stdout):
        raise RuntimeError('old build did not exhibit the prespecified tie-bias diagnostic')
    return dict(state='passed' if corrected else 'expected_old_bias_detected', source=inputs,
                result_sha256=sha(evidence), test_log_sha256=sha(output / 'go-test.jsonl'))


def run(output, old_binary, corrected_binary, old_source, corrected_source, *, workers=4, replicates=1, horizon=512):
    output = Path(output).resolve()
    binaries = {'old': Path(old_binary).resolve(), 'corrected': Path(corrected_binary).resolve()}
    selected = tasks(replicates=replicates, horizon=horizon)
    jobs = [(task, build) for task in selected for build in binaries]
    manifest = dict(schema=1, scope='bounded workflow verification' if replicates == 1 else 'build comparison',
        points=POINTS, horizon=horizon, replicates=replicates, tasks=selected,
        binaries={name: dict(path=str(path), sha256=sha(path), build_info=subprocess.check_output(['go','version','-m',str(path)], text=True))
                  for name, path in binaries.items()})
    with session_lock(output / 'runtime'):
        freeze_manifest(output / 'study.json', manifest)
        journal = TaskJournal(output / 'runtime')

        def path(job):
            task, build = job
            return output / 'observations' / task.id / (build + '.json')

        def cached(job):
            if not path(job).is_file():
                return False
            observed = parse_dataclass(ArmObservation, read_json(path(job)))
            return paired.complete_raw(output, observed)

        def execute(job):
            task, build = job
            return paired.observe(binaries[build], output, task, 'full', build, observation_steps(horizon), checkpoints=(0,horizon))

        def persist(job, result):
            atomic_json(path(job), result)

        adapter = TaskAdapter(lambda job: job[0].id + '/' + job[1], cached, execute, persist)
        execute_tasks(jobs, adapter, workers=workers, journal=journal, raise_failures=True)
        finished = journal.finish([task.id+'/'+build for task,build in jobs])
        if finished.completed != len(jobs):
            raise RuntimeError('build comparison incomplete')
        rows, degrees, differences = [], [], []
        for task in selected:
            pair = {}
            for build in binaries:
                observed = parse_dataclass(ArmObservation, read_json(path((task,build))))
                initial = paired.physical_checkpoint(paired.checkpoint_path(output, task, 'full', build, 0))
                terminal = paired.physical_checkpoint(paired.checkpoint_path(output, task, 'full', build, horizon))
                matrix = np.zeros((500,500), dtype=np.int64)
                for actor, followees in terminal.data.Graph.adjacency.items():
                    for followee in followees:
                        matrix[actor, followee] = 1
                outdegree, indegree = matrix.sum(axis=1), matrix.sum(axis=0)
                point = observed.endpoints[-1]
                row = dict(task=task.id, build=build, alpha=task.metadata.HKParams.Influence,
                    q=task.metadata.HKParams.RewiringRate, p=task.metadata.HKParams.RepostRate,
                    policy=task.metadata.RecsysFactoryType, replicate=task.replicate, initial_sha256=initial_identity(initial),
                    separation=point.pathway.separation, excess_concordance=point.pathway.excess_concordance,
                    triads=int(get_triads_stats(matrix)[0]), outdegree_mean=float(outdegree.mean()),
                    outdegree_std=float(outdegree.std()), indegree_std=float(indegree.std()))
                rows.append(row)
                pair[build] = row
                degrees.extend(dict(task=task.id, build=build, node=i, indegree=int(indegree[i]), outdegree=int(outdegree[i])) for i in range(500))
            if pair['old']['initial_sha256'] != pair['corrected']['initial_sha256']:
                raise ValueError('old/corrected physical initialization or RNG differs: ' + task.id)
            for metric in ('separation','excess_concordance','triads','outdegree_mean','outdegree_std','indegree_std'):
                differences.append(dict(task=task.id, metric=metric, old=pair['old'][metric], corrected=pair['corrected'][metric],
                    difference=pair['corrected'][metric]-pair['old'][metric]))
        write_tables(output / 'analysis.sqlite', {'runs': rows, 'degrees':degrees, 'paired_differences':differences})
        test_generation = sha(Path(__file__).parent / 'native/permutation_test.go')[:16]
        permutations = {name: permutation_audit(source, output / 'id-permutation' / test_generation / name, corrected=name=='corrected')
                        for name, source in (('old',old_source),('corrected',corrected_source))}
        result = dict(state='complete', scope=manifest['scope'], trajectories=len(jobs), paired_initial_states=len(selected),
            horizon=horizon, physical_pairing='graph, opinions, posts, counters and RNG; recommender cache is not a cross-build recovery input',
            id_permutation=permutations, analysis_sha256=sha(output / 'analysis.sqlite'),
            analysis_source_sha256={path.name: sha(path) for path in (Path(__file__),Path(__file__).with_name('design.py'))})
        atomic_json(output / 'verification.json', result)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('output','old-binary','corrected-binary','old-source','corrected-source'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--replicates', type=int, default=1)
    parser.add_argument('--horizon', type=int, default=512)
    args = parser.parse_args(argv)
    return run(args.output, args.old_binary, args.corrected_binary, args.old_source, args.corrected_source,
               workers=args.workers, replicates=args.replicates, horizon=args.horizon)


if __name__ == '__main__':
    main()
