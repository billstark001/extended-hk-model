"""Measure all three histories with the same canonical metric implementations."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import statistics
import platform

import networkx as nx
import numpy as np
import scipy

from common.io.json import fingerprint, sha
from ehk.metrics.evaluation import MeasurementEvaluator
from ehk.metrics.polarization import opinion_peak_count
from ehk.metrics.protocol import METRIC_PROTOCOL
from ehk.metrics.state import MeasurementRecord
from ehk.metrics.trajectory import pathway_index
from ehk.micro.observables import calc_active_step, get_triads_stats
from experiments.paper.validation.simulator_audit.runtime import endpoint_pathway


def measurement_binding():
    import ehk.metrics
    import common.numerics
    root = Path(ehk.metrics.__file__).parent
    return dict(protocol='canonical_adaptive_B4081_endpoint_completed_v1',
                numerical_protocol=asdict(METRIC_PROTOCOL),
                versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,networkx=nx.__version__),
                graph_order='sorted node/edge IDs at measurement only',
                source_files={p.name: sha(p) for p in sorted(root.glob('*.py'))},
                numerics_sources={p.name: sha(p) for p in sorted(Path(common.numerics.__file__).parent.glob('*.py'))},
                audit_analysis_sha256=sha(Path(__file__)),
                observable_sources=sha(Path(__file__).parents[4]/'src/ehk/micro/observables.py'))


def read_history(path, request):
    """Reject missing updates, invalid rewires and incomplete natural-stop receipts."""
    initial = done = None
    opinions, rewires, stable = [], [], 0
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            kind = row['type']
            if kind == 'initial' and initial is None and not opinions:
                initial = row
                opinions.append(row['initial']['opinions'])
            elif kind == 'step' and initial is not None and done is None:
                if row['step'] != len(opinions) or len(row['opinions']) != len(request['fixture']['nodes']):
                    raise ValueError('native history has missing or malformed updates')
                opinions.append(row['opinions'])
                rewires.append(row['rewires'] or [])
                delta = row['max_opinion_change']
                if not np.isfinite(delta) or delta < 0:
                    raise ValueError('invalid opinion-change statistic')
                stable = stable+1 if not rewires[-1] and delta < 1e-7 else 0
                if stable > 61:
                    raise ValueError('native execution continued beyond its natural stopping rule')
            elif kind == 'done' and done is None:
                done = row
            else:
                raise ValueError('invalid native history record order')
    if initial is None or done is None or done['stop_step'] != len(opinions)-1 or not 0 < done['stop_step'] <= request['max_steps']:
        raise ValueError('native history lacks a complete terminal receipt')
    if done['stop_reason'] not in ('natural_stop', 'max_steps'):
        raise ValueError('invalid stop reason')
    if any(not isinstance(done.get(k),(int,float)) or not np.isfinite(done[k]) or done[k] < 0
           for k in ('native_seconds','model_seconds')):
        raise ValueError('invalid native execution timing')
    if done['stop_reason'] == 'max_steps' and done['stop_step'] != request['max_steps']:
        raise ValueError('early max-step receipt')
    if (done['stop_reason'] == 'natural_stop') != (stable == 61):
        raise ValueError('terminal receipt disagrees with the natural stopping rule')
    physical = initial['initial']
    expected = request['fixture']
    if physical['step'] != 0 or any(physical[k] != expected[k] for k in ('nodes', 'edges', 'opinions')):
        raise ValueError('actual initialized graph/opinions do not match the common fixture')
    if not initial.get('initial_rng') or not physical['posts'] or len(physical['counters']) != len(expected['nodes']) or len(physical['sums']) != len(expected['nodes']):
        raise ValueError('incomplete actual initial-state certificate')
    values = np.asarray(opinions, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('nonfinite native opinions')
    return initial, done, values, rewires


class GraphReplay:
    def __init__(self, initial, rewires):
        self.nodes, self.initial = initial['nodes'], set(map(tuple, initial['edges']))
        self.rewires = rewires
        self.step, self.edges = 0, set(self.initial)

    def __call__(self, step):
        step = int(step)
        if not 0 <= step <= len(self.rewires):
            raise ValueError('requested state is outside the actual history')
        if step < self.step:
            self.step, self.edges = 0, set(self.initial)
        for changes in self.rewires[self.step:step]:
            for change in changes:
                actor, old, new = change['agent'], change['unfollow'], change['follow']
                if (actor, old) not in self.edges or (actor, new) in self.edges or actor == new:
                    raise ValueError('invalid successful rewiring ledger')
                self.edges.remove((actor, old))
                self.edges.add((actor, new))
        self.step = step
        graph = nx.DiGraph()
        graph.add_nodes_from(self.nodes)
        graph.add_edges_from(sorted(self.edges))
        return graph


def measure(path, request, current_binary):
    initial, done, opinions, rewires = read_history(path, request)
    replay = GraphReplay(initial['initial'], rewires)
    record = MeasurementRecord(opinions, done['stop_step'], request['epsilon'], replay)
    x, h, p, s = MeasurementEvaluator().indices(record)
    terminal = replay(done['stop_step'])
    adjacency = nx.to_numpy_array(terminal, nodelist=initial['initial']['nodes'], dtype=np.int64)
    indegree, outdegree = adjacency.sum(axis=0), adjacency.sum(axis=1)
    active = calc_active_step(x,s,.98,.75)[1]
    native = endpoint_pathway(current_binary, initial['initial']['nodes'], sorted(replay.edges), opinions[-1].tolist(), request['epsilon'])
    event_count = sum(map(len, rewires))
    event_step_sum = sum(step*len(events) for step, events in enumerate(rewires, 1))
    summary = dict(stop_step=done['stop_step'], stop_reason=done['stop_reason'],
        native_seconds=done['native_seconds'], model_seconds=done['model_seconds'],
        model_seconds_per_step=done['model_seconds']/done['stop_step'],
        native_seconds_per_step=done['native_seconds']/done['stop_step'],
        ip=float(p[-1]), is_index=float(s[-1]), ih=float(h[-1]), iw=pathway_index(p, h),
        active_step=active, opinion_peak_count=opinion_peak_count(opinions[-1]), opinion_variance=float(opinions[-1].var()),
        rewires=event_count, mean_rewire_step=event_step_sum/event_count if event_count else None,
        triads=int(get_triads_stats(adjacency)[0]), outdegree_mean=float(outdegree.mean()),
        outdegree_std=float(outdegree.std()), indegree_std=float(indegree.std()), **native,
        initial_physical_sha256=fingerprint(initial['initial']), initial_rng_sha256=fingerprint(initial['initial_rng']))
    trajectories = [dict(step=int(t), ip=float(pi), is_index=float(si), ih=float(hi)) for t,pi,si,hi in zip(x,p,s,h,strict=True)]
    degrees = [dict(node=i, indegree=int(a), outdegree=int(b)) for i,(a,b) in enumerate(zip(indegree,outdegree,strict=True))]
    return dict(summary=summary, trajectories=trajectories, degrees=degrees, initial=initial)


def timing_summary(rows, *, by_cell=False):
    groups = defaultdict(list)
    keys = ('build', 'alpha', 'q', 'p', 'setting') if by_cell else ('build',)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for key, members in sorted(groups.items()):
        record = dict(zip(keys, key, strict=True), n=len(members))
        for metric in ('wall_seconds', 'native_seconds', 'model_seconds', 'model_seconds_per_step',
                       'wall_seconds_per_step', 'native_seconds_per_step', 'measurement_seconds', 'stop_step'):
            values = [row[metric] for row in members]
            record[metric+'_mean'] = statistics.mean(values)
            record[metric+'_std'] = statistics.stdev(values) if len(values)>1 else None
        record['total_model_seconds_per_step'] = sum(r['model_seconds'] for r in members)/sum(r['stop_step'] for r in members)
        result.append(record)
    return result


def first_divergence(left_path, right_path, left_stop, right_stop):
    """Exact physical first differences on actual updates, not adaptive metric grids.

    Stop once both first differences are known. Different record lengths remain
    separate from within-common-prefix differences and are never padded.
    """
    def states(path):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            first = json.loads(next(stream))['initial']
            edges = set(map(tuple,first['edges']))
            yield 0, first['opinions'], edges
            for line in stream:
                row = json.loads(line)
                if row['type'] != 'step':
                    return
                for event in row['rewires'] or []:
                    edges.remove((event['agent'],event['unfollow']))
                    edges.add((event['agent'],event['follow']))
                yield row['step'], row['opinions'], edges

    opinion_step = graph_step = None
    compared = 0
    left_states, right_states = states(left_path), states(right_path)
    try:
        for left,right in zip(left_states,right_states):
            if left[0] != right[0]:
                raise ValueError('different actual update grids in paired histories')
            compared = left[0]
            if opinion_step is None and left[1] != right[1]:
                opinion_step = compared
            if graph_step is None and left[2] != right[2]:
                graph_step = compared
            if opinion_step is not None and graph_step is not None:
                break
    finally:
        left_states.close()
        right_states.close()
    return dict(first_opinion_difference_step=opinion_step,first_graph_difference_step=graph_step,
                left_stop=left_stop,right_stop=right_stop,
                first_length_difference_step=min(left_stop,right_stop)+1 if left_stop!=right_stop else None,
                common_prefix_end=min(left_stop,right_stop),compared_through=compared,
                comparison='exact float64 opinion values and directed edge sets')
