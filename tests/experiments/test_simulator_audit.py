from collections import defaultdict

import pytest

from common.io.json import canonical
from experiments.paper.validation.simulator_audit.design import tasks


def test_bounded_and_formal_build_comparison_counts_and_pairing():
    assert len(tasks()) == 12  # each task runs against both builds
    assert len(tasks(replicates=8, horizon=20000)) * 2 == 192
    seeds = defaultdict(set)
    for task in tasks():
        params = task.metadata.HKParams
        seeds[params.Influence, params.RewiringRate, task.replicate].add(canonical(task.metadata.RNG))
        assert task.metadata.NodeCount == 500
        assert task.metadata.CheckpointSteps == (0,512)
    assert all(len(values) == 1 for values in seeds.values())


@pytest.mark.parametrize('options', [{'replicates':True}, {'replicates':0}, {'horizon':0}])
def test_bad_build_audit_scope_is_rejected(options):
    with pytest.raises(ValueError):
        tasks(**options)


def test_initial_certificate_excludes_cache_but_preserves_rng_and_graph():
    from dataclasses import replace
    from smp_bindings.domain import GraphState, ModelState, Snapshot
    from experiments.paper.validation.simulator_audit.__main__ import initial_identity
    state = ModelState(CurStep=0,Graph=GraphState(nodes={0:{},1:{}},adjacency={0:{1:{}},1:{}}),
        Opinions=(0.,.5),Posts={},RNGStates={'dynamics':b'root'},RecsysDumpData=b'old cache')
    snapshot = Snapshot(dynamics_type='HK',data=state)
    assert initial_identity(snapshot)==initial_identity(replace(snapshot,data=replace(state,RecsysDumpData=b'new cache')))
    assert initial_identity(snapshot)!=initial_identity(replace(snapshot,data=replace(state,RNGStates={'dynamics':b'changed'})))
    with pytest.raises(ValueError,match='lacks the actual RNG'):
        initial_identity(replace(snapshot,data=replace(state,RNGStates=None)))
