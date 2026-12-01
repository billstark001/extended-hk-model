"""Scientific identities, trajectory authentication and original execution timing."""
import gzip
import json

import pytest

from experiments.paper.validation.simulator_audit import analysis, design


def test_full_matrix_and_common_initialization_bank():
    tasks = design.tasks()
    assert len(tasks)*len(design.BUILDS) == 2304
    assert {t.setting for t in tasks} == {'st0','op0','op2','op6'}
    assert {t.max_steps for t in tasks} == {20000}
    physical = design.fixture(0,node_count=20,expected_degree=3)
    assert physical == design.fixture(0,node_count=20,expected_degree=3)
    assert physical != design.fixture(1,node_count=20,expected_degree=3)
    requests = [task.request(physical) for task in tasks if task.replicate==0]
    assert len({(r['seed1'],r['seed2']) for r in requests}) == 1
    assert all(r['fixture'] is physical for r in requests)
    assert sorted({r['history'] for r in requests}) == [0,2,6]


@pytest.mark.parametrize('options',[dict(replicates=True),dict(replicates=0),dict(max_steps=0),dict(points=()),dict(points=((1.,1.),)),dict(reposts=(.3,))])
def test_invalid_design_rejected(options):
    with pytest.raises(ValueError):
        design.tasks(**options)


def test_graph_replay_supports_backward_adaptive_queries_and_isolated_nodes():
    replay=analysis.GraphReplay(dict(nodes=[0,1,2,3],edges=[[0,1]]),
        [[dict(agent=0,unfollow=1,follow=2)], [dict(agent=0,unfollow=2,follow=3)]])
    assert set(replay(2).edges)=={(0,3)}
    assert set(replay(0).edges)=={(0,1)}
    assert set(replay(1).nodes)=={0,1,2,3}
    assert set(replay(1).edges)=={(0,2)}
    broken=analysis.GraphReplay(dict(nodes=[0,1,2],edges=[[0,1],[0,2]]),
                                [[dict(agent=0,unfollow=1,follow=2)]])
    with pytest.raises(ValueError,match='invalid successful'):
        broken(1)


def history(tmp_path, *, steps=2, reason='max_steps', mutate=None):
    fixture=dict(nodes=[0,1,2],edges=[[0,1]],opinions=[-.5,0.,.5])
    request=dict(fixture=fixture,max_steps=steps)
    physical=dict(step=0,**fixture,posts=[dict(holder=i,author=i,opinion=x,step=-1) for i,x in enumerate(fixture['opinions'])],
                  counters=[[0]*4]*3,sums=[[0.]*4]*3)
    rows=[dict(type='initial',initial=physical,initial_rng={'test':'abcd'})]
    rows += [dict(type='step',step=i,opinions=fixture['opinions'],rewires=[],max_opinion_change=0.) for i in range(1,steps+1)]
    rows += [dict(type='done',stop_step=steps,stop_reason=reason,native_seconds=.2,model_seconds=.1)]
    if mutate:
        mutate(rows)
    path=tmp_path/'history.jsonl.gz'
    with gzip.open(path,'wt') as stream:
        stream.writelines(json.dumps(row)+'\n' for row in rows)
    return path,request


def test_native_receipt_and_common_fixture_authentication(tmp_path):
    path,request=history(tmp_path)
    initial,done,opinions,events=analysis.read_history(path,request)
    assert opinions.shape==(3,3) and done['stop_step']==2 and len(events)==2
    path,request=history(tmp_path,mutate=lambda rows: rows[0]['initial']['opinions'].__setitem__(0,.75))
    # Mutate request independently to ensure cert checks actual data, not just dimensions.
    request['fixture']['opinions'][0]=-.5
    with pytest.raises(ValueError,match='common fixture'):
        analysis.read_history(path,request)


def test_missing_update_and_invalid_natural_stop_are_rejected(tmp_path):
    path,request=history(tmp_path,mutate=lambda rows:rows.pop(1))
    with pytest.raises(ValueError,match='missing'):
        analysis.read_history(path,request)
    path,request=history(tmp_path,reason='natural_stop')
    with pytest.raises(ValueError,match='natural stopping'):
        analysis.read_history(path,request)
    path,request=history(tmp_path,steps=61,reason='natural_stop')
    assert analysis.read_history(path,request)[1]['stop_step']==61


def test_timing_uses_completed_original_runs_and_sample_standard_deviation():
    rows=[]
    for value in (1.,3.):
        rows.append(dict(build='march',alpha=.05,q=.05,p=.1,setting='op0',
            wall_seconds=value,native_seconds=value,model_seconds=value,measurement_seconds=value,
            model_seconds_per_step=value/10,native_seconds_per_step=value/10,wall_seconds_per_step=value/10,stop_step=10))
    summary=analysis.timing_summary(rows)[0]
    assert summary['n']==2
    assert summary['wall_seconds_mean']==2
    assert summary['wall_seconds_std']==pytest.approx(2**.5)
    assert summary['total_model_seconds_per_step']==.2
    assert analysis.timing_summary(rows,by_cell=True)[0]['setting']=='op0'


def test_first_divergence_reads_every_update_not_adaptive_samples(tmp_path):
    left_folder,right_folder=tmp_path/'left',tmp_path/'right'
    left_folder.mkdir();right_folder.mkdir()
    left,_=history(left_folder,steps=3)
    def alter(rows):
        rows[1]['opinions']=[-.45,0.,.5]
        rows[2]['rewires']=[dict(agent=0,unfollow=1,follow=2)]
    right,_=history(right_folder,steps=3,mutate=alter)
    result=analysis.first_divergence(left,right,3,3)
    assert result['first_opinion_difference_step']==1
    assert result['first_graph_difference_step']==2
    assert result['compared_through']==2
    assert result['first_length_difference_step'] is None
    same=analysis.first_divergence(left,left,3,3)
    assert same['first_opinion_difference_step'] is None
    assert same['first_graph_difference_step'] is None
    assert same['compared_through']==3
    short,_=history(right_folder,steps=2)
    length=analysis.first_divergence(left,short,3,2)
    assert length['first_length_difference_step']==3
    assert length['common_prefix_end']==2
