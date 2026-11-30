"""Fixed, result-independent selection and authenticated source preparation."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, cast
import json

import msgpack

from common.experiments.registry import TaskRegistry
from common.io.json import fingerprint, sha
from common.storage.documents import DocumentStore
from ehk.metrics.protocol import METRIC_REVISION, metric_protocol
from experiments.paper.reposting.natural_evolution.types import SourceSelection, StudyManifest, StudyTask

POINTS = ((.03, .01), (.03, .03), (.03, .1), (.1, .03), (.1, .1), (.1, .3))
AXIS = (.005, .01, .03, .05, .1, .3, .5, 1.)
POST_RATES = (0., .1, .25, .5)
POLICIES = (('OpinionM9', 'op0'), ('StructureM9', 'st'))
PRIMARY_NAMESPACE = 'ehk-paper-statistics-v3'
DEFAULT_DATASET = 'data2'
DEFAULT_DATA_ROOT = Path('F:/pathway-index-scan')
DEFAULT_PRIMARY = Path('E:/ResearchData/ehk/original/20261127/primary/stats-v3.sqlite')
DEFAULT_ANALYSIS_ID = 'e499b1ab5ff7ddc6480c5578127996e1945eecfd78af2f9a605f0fb7b93a267e'
MODEL_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Design:
    replicates: tuple[int, ...]
    reposts: tuple[float, ...]
    max_step: int | None


DESIGNS = TaskRegistry({'six_point': Design(tuple(range(12)), POST_RATES, None),
                        'smoke': Design((0,), (0., .5), 512)})


def _component(value: str, label: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', value):
        raise ValueError(f'{label} must be a safe single path component')
    return value


def _reference_label(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} must be nonempty')
    return value.strip()


def source_selection(data_root: Path, primary_database: Path, analysis_id: str, *,
                     dataset: str = DEFAULT_DATASET, run_root: Path | None = None,
                     source_origin: str | None = None, primary_namespace: str = PRIMARY_NAMESPACE) -> SourceSelection:
    """Resolve source layout and database keys independently of the fixed design."""
    dataset = _component(dataset, 'dataset')
    root = run_root if run_root is not None else data_root / dataset / 'run'
    return dict(dataset=dataset, run_root=str(root.resolve()), primary_database=str(primary_database.resolve()),
                analysis_id=_reference_label(analysis_id, 'analysis_id'),
                source_origin=_reference_label('original-' + dataset if source_origin is None else source_origin,
                                               'source_origin'),
                primary_namespace=_reference_label(primary_namespace, 'primary_namespace'))


def coordinates(profile: str, *, dataset: str = DEFAULT_DATASET) -> list[dict[str, Any]]:
    dataset = _component(dataset, 'dataset')
    selected = DESIGNS.select(profile)[0]
    tasks = []
    for alpha, q in POINTS:
        for policy, suffix in POLICIES:
            for p in selected.reposts:
                for replicate in selected.replicates:
                    name = f's_grad_sim{replicate}_rw{AXIS.index(q)}_dc{AXIS.index(alpha)}_rt{POST_RATES.index(p)}_{suffix}'
                    tasks.append(dict(id=dataset + '__' + name, run_id=name, dataset=dataset, replicate=replicate,
                                      alpha=alpha, q=q, p=p, policy=policy, history=0,
                                      parameter_cell=f'a{alpha:g}_q{q:g}',
                                      region='balanced' if alpha == q else 'influence' if alpha > q else 'rewiring'))
    return tasks


def observed_source(source: Path) -> list[dict[str, Any]]:
    """Use the primary archive's exact small-hash/bulk-stat identity convention."""
    source = source.resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    records = []
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Source aliases are not allowed: {path}')
        if not path.is_file() or path.name.endswith(('.log', '-shm')) or path.name.startswith('.'):
            continue
        if path.name in ('session.lock', 'active.lock', 'job.lock', 'logfile.log'):
            continue
        info = path.stat()
        if path.name.endswith(('-wal', '-journal')):
            if info.st_size:
                raise ValueError(f'Refuse live or journal-bearing source: {path}')
            continue
        digest = sha(path) if path.name in ('metadata.json', 'trajectory.json', 'finished.txt') or path.name.startswith('finished-') else None
        record = dict(path=path.relative_to(source).as_posix(), size=info.st_size, mtime_ns=info.st_mtime_ns)
        if digest is not None:
            record['sha256'] = digest
        records.append(record)
    return records


def authenticate_task(task: dict[str, Any], data_root: Path, primary: DocumentStore,
                      analysis_id: str, primary_database: Path, *, run_root: Path | None = None,
                      source_origin: str | None = None, primary_namespace: str = PRIMARY_NAMESPACE) -> StudyTask:
    selection = source_selection(data_root, primary_database, analysis_id, dataset=task['dataset'],
                                 run_root=run_root, source_origin=source_origin, primary_namespace=primary_namespace)
    source = (Path(selection['run_root']) / _component(task['run_id'], 'run_id')).resolve()
    origin, analysis_id = selection['source_origin'], selection['analysis_id']
    primary_namespace = selection['primary_namespace']
    row = primary.get(primary_namespace, fingerprint([analysis_id, origin, task['run_id']]))
    if row is None or row.get('complete') is not True or row.get('stale'):
        raise ValueError(f'Missing or incomplete primary reference: {task["id"]}')
    if row.get('name') != task['run_id'] or row.get('origin') != origin or row.get('analysis_id') != analysis_id:
        raise ValueError(f'Primary reference identity differs from selected source: {task["id"]}')
    if (row.get('mode') != 'gradation' or row.get('metric_revision') != METRIC_REVISION
            or row.get('endpoint_complement') is not True
            or fingerprint(row.get('protocol', {}).get('metrics')) != fingerprint(metric_protocol(endpoint_complement=True))):
        raise ValueError('Primary reference does not use the adopted completed pathway protocol')
    metadata = row.get('metadata')
    expected_hk = dict(Tolerance=.45, Influence=task['alpha'], RewiringRate=task['q'], RepostRate=task['p'])
    if (not isinstance(metadata, dict) or metadata.get('UniqueName') != task['run_id']
            or metadata.get('DynamicsType') != 'HK' or metadata.get('HKParams') != expected_hk
            or metadata.get('RecsysFactoryType') != task['policy']
            or metadata.get('PostRetainCount') != 0 or metadata.get('NodeCount') != 500):
        raise ValueError(f'Certified source parameters differ from fixed design: {task["id"]}')
    identity = row.get('source') or {}
    source_files = observed_source(source)
    if (not source_files or source_files != identity.get('files')
            or fingerprint(source_files) != identity.get('fingerprint')):
        raise ValueError(f'Physical source differs from certified primary input: {task["id"]}')
    snapshots = [source / record['path'] for record in source_files if record['path'].startswith('snapshot-')]
    if not snapshots:
        raise ValueError('Expected a saved completed archive snapshot')
    snapshot = msgpack.unpackb(max(snapshots).read_bytes(), raw=False, strict_map_key=False)
    if snapshot.get('DynamicsType') != 'HK':
        raise ValueError('Snapshot dynamics differ from certified metadata')
    data = snapshot['Data']
    if isinstance(data, bytes):
        data = msgpack.unpackb(data, raw=False, strict_map_key=False)
    terminal = row.get('step')
    if len(data['Opinions']) != 500 or type(terminal) is not int or data['CurStep'] - 1 != terminal:
        raise ValueError('Snapshot population/terminal differs from primary reference')
    iw = row.get('pathway_integral')
    if isinstance(iw, bool) or not isinstance(iw, (float, int)) or not math.isfinite(iw):
        raise ValueError('Primary completed I_w is missing or nonfinite')
    reference = dict(database=selection['primary_database'], namespace=primary_namespace,
                     analysis_id=analysis_id, origin=origin, I_w=iw, metric_revision=METRIC_REVISION,
                     terminal_step=terminal, source_fingerprint=identity['fingerprint'], metadata=metadata,
                     metric_protocol=fingerprint(row['protocol']['metrics']))
    return cast(StudyTask, dict(task, source=str(source), source_files=source_files,
                               source_fingerprint=identity['fingerprint'], metadata=metadata,
                               terminal_step=terminal, pathway='PbS' if iw < .6 else 'SbP',
                               primary_reference=dict(reference, fingerprint=fingerprint(reference))))


def protocol(profile: str, options: dict[str, Any], *, dataset: str = DEFAULT_DATASET) -> dict[str, Any]:
    return dict(definition_version=2, branch_ledger_version=1, epsilon=.45, history=0, population=500,
                source_compatibility='legacy_header_actor',
                horizons=[64, 128, 256], taus=[8, 16, 32], primary_horizon=128, primary_tau=16,
                stop_at_contact=options['bridges']['stop_at_contact'], native_options=options,
                analysis_scopes=['union', 'pair', 'side0', 'side1'],
                collection=dict(profile='lifecycle', channels=['U', 'O', 'P', 'S'],
                                scopes=['union', 'pair'], products=['summaries', 'series', 'episodes']),
                acquisition=dict(method='first_union_epoch_prefix', initial_end=512, discovery_scopes=['union', 'pair'],
                                 max_epoch_age=256, closure_lookahead=1),
                max_step=DESIGNS.select(profile)[0].max_step, observation_stride=1,
                selection=f'{dataset} fixed replicate IDs {list(DESIGNS.select(profile)[0].replicates)}; no outcome selection',
                interpretation='Conditional descriptive pathways; equal IDs do not certify paired initial states')


def code_identity() -> dict[str, str]:
    # Measurement and derived analysis have separate identities. Editing a
    # renderer or survival estimator must not invalidate untouched native data;
    # analysis.py independently binds all estimator/store sources in its output.
    paths = [Path(__file__).parent / name for name in ('design.py', 'study.py', 'types.py')]
    paths.append(MODEL_ROOT / 'src/ehk/micro/bridge_collection.py')
    return {p.relative_to(MODEL_ROOT).as_posix(): sha(p) for p in sorted(paths)}


def load_manifest(directory: Path) -> StudyManifest:
    value = json.loads((Path(directory) / 'study.json').read_text(encoding='utf-8'))
    if value.get('schema') != 1 or fingerprint({k: v for k, v in value.items() if k != 'manifest_sha256'}) != value.get('manifest_sha256'):
        raise ValueError('Frozen study manifest content/hash mismatch')
    tasks = value.get('tasks', [])
    if not tasks or len({task['id'] for task in tasks}) != len(tasks):
        raise ValueError('Empty study or duplicate task identifiers')
    return cast(StudyManifest, value)
