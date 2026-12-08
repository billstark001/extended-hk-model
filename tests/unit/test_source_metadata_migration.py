"""Offline migration preserves ordinary data and resumes real committed WAL."""
import copy
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import sqlite3

import lz4.frame
import msgpack

import pytest

from common.io.json import canonical, fingerprint
from common.storage.documents import DocumentStore, encode_document
from ehk.analysis.models import AnalysisProtocol
from ehk.analysis.statistics import source_identity
from ehk.micro.scenarios import create_scenario_metadata
from tools.data import normalize_sqlite_sources as migration
from tools.data import source_normalization as core
from ehk.domain import InputIdentity, parse_dataclass
from experiments.paper.mechanisms.pathway_formation.contracts import (
    ArmIdentity, ArmMeasurement, IndexRow, IntegralRow, arm_identity_key)


def wire(value):
    return json.loads(canonical(encode_document(value)))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


@pytest.fixture
def prepared(tmp_path):
    dataset, config = tmp_path / 'dataset', tmp_path / 'config'
    raw = dataset / 'raw/one'; raw.mkdir(parents=True); config.mkdir()
    payload = raw / 'data.bin'; payload.write_bytes(b'original')
    old = source_identity(raw); payload.write_bytes(b'changed!')
    current = source_identity(raw)
    metadata = create_scenario_metadata('one')
    body = {'name':'one', 'origin':'fixture', 'analysis_id':'historical', 'source':wire(old),
            'requested_metadata':wire(metadata), 'task_fingerprint':fingerprint((metadata,old)),
            'protocol':wire(AnalysisProtocol(versions={'producer':'真实旧生产者'})), 'g_index_mean_active':.125}
    database = dataset / 'statistics/stats.sqlite'
    key = fingerprint(['historical','fixture','one'])
    with DocumentStore(database) as store:
        store.put('ehk-paper-statistics-v3', key, body)
        store.put('untouched','producer',{'sha256':'a'*64, 'scientific_values':[1.,2.]})
    ids = config / 'sources.json'; write_json(ids,{'raw/one':wire(current)})
    plan = {'schema':migration.SCHEMA, 'archive':'audits/source-normalization',
            'source_identities':{'path':'sources.json','sha256':hashlib.sha256(ids.read_bytes()).hexdigest()},
            'databases':[{'path':'statistics/stats.sqlite','kind':'statistics',
                          'namespace':'ehk-paper-statistics-v3','count':1,'before':migration.physical(database)}]}
    plan_path = config / 'plan.json'; write_json(plan_path,plan)
    return dataset,plan_path,database,key,body,plan,current


def context(prepared):
    return migration.load_plan(prepared[1], prepared[0])


def test_dry_run_is_read_only_and_apply_keeps_science_and_originals(prepared):
    dataset,plan_path,database,key,before,plan,current = prepared
    digest = migration.physical(database)
    assert migration.main(['--dataset',str(dataset),'--plan',str(plan_path)])['status']=='dry-run'
    assert migration.physical(database)==digest
    assert not Path(str(database)+'-wal').exists() and not Path(str(database)+'-shm').exists()
    assert not (plan_path.parent/'plan.work').exists() and not (dataset/plan['archive']).exists()
    assert migration.main(['--dataset',str(dataset),'--plan',str(plan_path),'--apply'])['status']=='complete'
    archive=dataset/plan['archive']/'originals/statistics/stats.sqlite'
    assert migration.matches(migration.physical(archive),plan['databases'][0]['before'])
    with DocumentStore(database,readonly=True) as store:
        after=store.get('ehk-paper-statistics-v3',key)
        assert after['g_index_mean_active']==before['g_index_mean_active']
        assert after['protocol']==before['protocol']
        assert after['source']['directory']=='../raw/one'
        assert after['source']['fingerprint']==current.fingerprint
        assert store.get('untouched','producer')=={'sha256':'a'*64,'scientific_values':[1.,2.]}
    assert migration.main(['--dataset',str(dataset),'--plan',str(plan_path),'--apply'])['status']=='complete'


def test_empty_metadata_sidecars_are_real_archived_preimages(prepared):
    dataset,plan_path,database,*_ = prepared
    for suffix in ('-wal','-journal'):
        Path(str(database)+suffix).write_bytes(b'')
    assert migration.apply(context(prepared))['status']=='complete'
    for suffix in ('-wal','-journal'):
        original=dataset/'audits/source-normalization/originals'/('statistics/stats.sqlite'+suffix)
        assert original.read_bytes()==b''


def test_real_crash_after_commit_resumes_without_any_candidate_database(prepared):
    dataset,plan_path,database,*_ = prepared
    script='''import sys
from tools.data import normalize_sqlite_sources as m
c=m.load_plan(sys.argv[1],sys.argv[2])
original=m.publish_one
def crash(context,journal,entry):
    return original(context,journal,entry,failpoint="crash-after-commit")
m.publish_one=crash
m.apply(c)
'''
    result=subprocess.run([sys.executable,'-c',script,str(plan_path),str(dataset)],capture_output=True,text=True)
    assert result.returncode==97, result.stderr
    wal=Path(str(database)+'-wal')
    assert wal.exists() and wal.stat().st_size>0
    packet=json.loads((plan_path.parent/'plan.work/packet.json').read_text(encoding='utf-8'))
    with migration.immutable(database) as alone:
        assert migration.database_state(alone)==packet['entries'][0]['before_state']
    assert not list((plan_path.parent/'plan.work').rglob('*.sqlite'))
    assert migration.apply(context(prepared))['status']=='complete'
    with migration.immutable(database) as alone:
        assert migration.database_state(alone)==packet['entries'][0]['after_state']


def test_packet_bootstrap_interruption_reconstructs_before_any_publication(prepared,monkeypatch):
    dataset,plan_path,database,*_=prepared
    Path(str(database)+'-wal').write_bytes(b'')
    before=migration.physical(database)
    original=migration.Journal.append
    def stop(journal,event):
        if event['operation']=='prepare':raise InterruptedError('before-first-intent')
        return original(journal,event)
    monkeypatch.setattr(migration.Journal,'append',stop)
    with pytest.raises(InterruptedError):migration.apply(context(prepared))
    assert migration.physical(database)==before
    assert not (dataset/'audits/source-normalization').exists()
    monkeypatch.setattr(migration.Journal,'append',original)
    assert migration.apply(context(prepared))['status']=='complete'


@pytest.mark.parametrize('valid_prefix',[True,False])
def test_interrupted_original_copy_is_resumed_only_when_its_registered_bytes_match(prepared,monkeypatch,valid_prefix):
    dataset,plan_path,database,*_=prepared
    before=migration.physical(database)
    original=migration.Journal.archive
    def stop(journal,relative_path,source,expected):
        destination=journal.original(relative_path);destination.parent.mkdir(parents=True,exist_ok=True)
        journal.append(dict(operation='archive',state='prepared',path=relative_path,expected=expected))
        destination.write_bytes(Path(source).read_bytes()[:64] if valid_prefix else b'unknown unrelated bytes')
        raise InterruptedError('interrupted-original-copy')
    monkeypatch.setattr(migration.Journal,'archive',stop)
    with pytest.raises(InterruptedError):migration.apply(context(prepared))
    assert migration.physical(database)==before
    monkeypatch.setattr(migration.Journal,'archive',original)
    if valid_prefix:
        assert migration.apply(context(prepared))['status']=='complete'
    else:
        with pytest.raises(RuntimeError,match='source prefix'):migration.apply(context(prepared))
        assert migration.physical(database)==before


@pytest.mark.parametrize('mutation', ['source','metadata','nonempty-wal','plan-schema','source-reference'])
def test_unknown_or_changed_inputs_fail_before_publication(prepared,mutation):
    dataset,plan_path,database,key,before,plan,current=prepared
    if mutation=='source': (dataset/'raw/one/data.bin').write_bytes(b'tampered')
    elif mutation=='metadata':
        with DocumentStore(database) as store:store.put('untouched','added',{'different':True})
    elif mutation=='nonempty-wal': Path(str(database)+'-wal').write_bytes(b'unowned state')
    elif mutation=='plan-schema':
        changed=copy.deepcopy(plan);changed['guess_old_paths']=True;write_json(plan_path,changed)
    else: (plan_path.parent/'sources.json').write_bytes(b'{}')
    digest=migration.physical(database)
    with pytest.raises((ValueError,RuntimeError)):
        migration.main(['--dataset',str(dataset),'--plan',str(plan_path),'--apply'])
    assert migration.physical(database)==digest
    assert not (dataset/plan['archive']).exists()


@pytest.mark.parametrize('target', ['archive','staging'])
def test_migration_outputs_cannot_enter_authenticated_raw_tree(prepared,target):
    dataset,plan_path,database,key,before,plan,current=prepared
    if target=='archive':
        plan['archive']='raw/one/audit';write_json(plan_path,plan)
    else:
        original_dir=plan_path.parent
        nested=dataset/'raw/one/plan.json'
        shutil.copyfile(original_dir/'sources.json',nested.parent/'sources.json')
        write_json(nested,plan);plan_path=nested
    with pytest.raises(ValueError,match='separate'):
        migration.load_plan(plan_path,dataset)


def test_shared_core_uses_normal_control_key_without_relabeling_historical_protocol(prepared):
    dataset,plan_path,database,key,before,plan,current=prepared
    old=parse_dataclass(InputIdentity,before['source'])
    protocol=AnalysisProtocol(versions={'producer':'original'},analysis_sources={'historic.py':'a'*64})
    identity=ArmIdentity('plan','pair','full',old,protocol)
    record=ArmMeasurement(identity,(IndexRow('pair','baseline',0,'full',4,.1,.2,.3),),
                          IntegralRow('pair','baseline',0,'full',4,.125,True))
    result_key,result,_=core.transform(wire(record),fingerprint(identity),'controls',database,
        {'raw/one':wire(current)},{},dataset=dataset)
    restored=parse_dataclass(ArmMeasurement,result)
    assert result_key==arm_identity_key(restored.identity)
    assert result['identity']['analysis']==wire(protocol)
    assert result['integral']==wire(record)['integral']
    assert result['identity']['source']['directory']=='../raw/one'


def test_shared_core_collection_resolves_exact_owner_even_when_old_hashes_repeat(prepared):
    dataset,plan_path,database,key,before,plan,current=prepared
    for profile,newsha in [('staged','c'*64),('staged_timing','d'*64)]:
        identity={'profile':profile,'raw_record':'raw/one','binary_sha256':'a'*64}
        value={'identity':identity,'configuration_fingerprint':'a'*64,
               'raw_sha256':{'events.db':'a'*64,'events.db-wal':'b'*64,'metadata.json':'a'*64},
               'result':{'I_w':.125}}
        owner='studies/'+profile
        containers={owner+'/raw/one/events.db':{'before':{'main':{'sha256':'a'*64},'wal':{'sha256':'b'*64}},
                                               'after':{'main':{'sha256':newsha}}}}
        result_key,result,_=core.transform(value,fingerprint(identity),'collection',database,{},containers,
            dataset=dataset,profile_roots={profile:owner})
        assert result_key==fingerprint(identity) and result['identity']==identity
        assert result['configuration_fingerprint']=='a'*64 and result['result']==value['result']
        assert result['raw_sha256']=={'events.db':newsha,'metadata.json':'a'*64}


def test_raw_precondition_rejects_legacy_trace_snapshot_and_accepts_standard_envelope(prepared):
    raw=prepared[0]/'raw/one'
    trace=raw/'exposure.jsonl.gz';trace.write_bytes(b'preserved trace bytes')
    envelope={'Data':b'opaque original inner bytes','Research':{'Options':{
        'ExposureTrace':'/old/mount/raw/one/exposure.jsonl.gz','TraceStart':0}}}
    snapshot=raw/'snapshot-one.msgpack'
    snapshot.write_bytes(msgpack.packb(envelope,use_bin_type=True))
    with pytest.raises(ValueError,match='checkpoint trace'):
        migration.portable_raw(raw)
    envelope['Research']['Options'].update(ExposureTrace='exposure.jsonl.gz',TracePathBase='run')
    snapshot.write_bytes(msgpack.packb(envelope,use_bin_type=True))
    checkpoint=raw/'checkpoint-000000004.msgpack.lz4'
    checkpoint.write_bytes(lz4.frame.compress(msgpack.packb(envelope,use_bin_type=True)))
    (raw/'snapshot-physical.msgpack').write_bytes(msgpack.packb({'Data':b'unchanged physical bytes'},use_bin_type=True))
    metadata=raw/'__MACOSX';metadata.mkdir()
    (metadata/'snapshot-metadata.msgpack').write_bytes(b'AppleDouble metadata, not msgpack')
    (raw/'._snapshot-metadata.msgpack').write_bytes(b'AppleDouble metadata')
    before=checkpoint.read_bytes()
    migration.portable_raw(raw)
    assert checkpoint.read_bytes()==before and trace.read_bytes()==b'preserved trace bytes'


def test_custom_trigger_schema_is_rejected_before_mutating_other_tables(prepared):
    dataset,plan_path,database,key,before,plan,current=prepared
    with closing(sqlite3.connect(database)) as connection:
        connection.executescript('CREATE TABLE scientific_values(value); INSERT INTO scientific_values VALUES (42);'
            'CREATE TRIGGER changed AFTER DELETE ON documents BEGIN DELETE FROM scientific_values; END;')
    plan['databases'][0]['before']=migration.physical(database);write_json(plan_path,plan)
    with pytest.raises(ValueError,match='triggers'):
        migration.main(['--dataset',str(dataset),'--plan',str(plan_path),'--apply'])
    with migration.immutable(database) as connection:
        assert connection.execute('SELECT value FROM scientific_values').fetchall()==[(42,)]
    assert not (dataset/plan['archive']).exists()
