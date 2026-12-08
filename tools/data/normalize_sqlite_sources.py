"""Explicit offline normalization of metadata for already sealed, portable raw.

Run from the checkout with ``python -m tools.data.normalize_sqlite_sources``.
Dry-run is the default. This tool never checkpoints raw databases, converts
jobs/checkpoints, changes historical producers, or supplies a reader fallback.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import time
import uuid

import lz4.frame
import msgpack

from common.io.json import canonical, fingerprint
from common.storage.sqlite_lifecycle import seal_connection
from ehk.analysis.statistics import source_identity
from tools.data.source_normalization import NAMESPACES, member, portable_source, relative, transform

SCHEMA = 'ehk-sqlite-source-normalization/v1'
CONTEXT_KEYS = ('EHK_CATALOG', 'EHK_PATH_MAP', 'EHK_CONTENT_RECEIPT', 'EHK_SOURCE_COMPATIBILITY')


def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate JSON member: ' + key)
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('nonfinite JSON constant: ' + value)
    return json.loads(data.decode('utf-8-sig'), object_pairs_hook=pairs, parse_constant=invalid)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def physical(path):
    path = Path(path)
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        after = os.fstat(stream.fileno())
    current = path.stat()
    signature = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    if signature(before) != signature(after) or signature(before) != signature(current):
        raise RuntimeError('file changed while hashing: ' + str(path))
    return dict(size=current.st_size, mtime_ns=current.st_mtime_ns, sha256=digest)


def descriptor(value):
    if (not isinstance(value, dict) or type(value.get('size')) is not int or value['size'] < 0
            or value.keys() - {'size', 'sha256', 'mtime_ns', 'device', 'file_id'}
            or not isinstance(value.get('sha256'), str) or len(value['sha256']) != 64
            or any(c not in '0123456789abcdef' for c in value['sha256'])):
        raise ValueError('expected nonnegative size and lowercase SHA256')
    return value


def matches(actual, expected):
    descriptor(expected)
    return actual['size'] == expected['size'] and actual['sha256'] == expected['sha256']


def sync_directory(path):
    if os.name != 'nt':
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def directory(path):
    missing, current = [], Path(path)
    while not current.exists():
        missing.append(current); current = current.parent
    Path(path).mkdir(parents=True, exist_ok=True)
    for item in missing:
        sync_directory(item.parent)


def atomic_json(path, value):
    directory(path.parent)
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.partial')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)
    sync_directory(path.parent)


def immutable(path):
    return closing(sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro&immutable=1', uri=True))


def database_state(connection):
    schema = connection.execute('SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name').fetchall()
    digest, counts = hashlib.sha256(), {}
    for namespace, key, body, updated in connection.execute(
            'SELECT namespace,key,body,updated_ns FROM documents ORDER BY namespace,key'):
        digest.update(canonical((namespace, key, body, updated)).encode()); digest.update(b'\n')
        counts[namespace] = counts.get(namespace, 0) + 1
    return dict(schema_sha256=fingerprint(schema), rows_sha256=digest.hexdigest(), namespaces=counts)


def integrity(connection):
    if connection.execute('PRAGMA integrity_check').fetchall() != [('ok',)] or connection.execute('PRAGMA foreign_key_check').fetchall():
        raise RuntimeError('SQLite integrity or foreign-key validation failed')


def ordinary_metadata(connection):
    columns = [row[1] for row in connection.execute('PRAGMA table_info(documents)')]
    if columns != ['namespace', 'key', 'body', 'updated_ns']:
        raise ValueError('unsupported document-table schema')
    if connection.execute("SELECT 1 FROM sqlite_schema WHERE type='trigger' LIMIT 1").fetchone():
        raise ValueError('metadata migration does not execute custom triggers')
    for (table,) in connection.execute("SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
        if connection.execute('SELECT 1 FROM pragma_foreign_key_list(?) LIMIT 1', (table,)).fetchone():
            raise ValueError('metadata migration does not reinterpret foreign-key dependencies')


def read_reference(owner, reference):
    if set(reference) != {'path', 'sha256'}:
        raise ValueError('reference requires exactly path/SHA256')
    path = member(owner, reference['path'])
    data = path.read_bytes()
    if sha(data) != reference['sha256']:
        raise ValueError('migration input reference SHA256 changed: ' + str(path))
    return strict_json(data)


def load_plan(path, dataset):
    if any(os.environ.get(key) for key in CONTEXT_KEYS):
        raise ValueError('use explicit plan inputs without ambient reader catalogs or compatibility maps')
    path, dataset = Path(path).resolve(), Path(dataset).resolve()
    data = path.read_bytes(); plan = strict_json(data)
    required = {'schema', 'archive', 'source_identities', 'databases'}
    if (not isinstance(plan, dict) or not required <= plan.keys()
            or plan.keys() - required - {'containers', 'old_roots', 'profile_roots'} or plan['schema'] != SCHEMA):
        raise ValueError('unsupported migration plan schema/fields')
    archive = member(dataset, plan['archive'])
    old_roots = plan.get('old_roots', [])
    if (not isinstance(old_roots, list) or any(not isinstance(x, str) or not x or '\\' in x
            or not (x.startswith('/') or (len(x) > 2 and x[1:3] == ':/')) for x in old_roots)):
        raise ValueError('old_roots must explicitly name old absolute roots')
    specs, targets = [], set()
    for spec in plan['databases']:
        if set(spec) != {'path', 'kind', 'namespace', 'count', 'before'}:
            raise ValueError('unknown metadata specification fields')
        target = member(dataset, spec['path'])
        if (spec['kind'] not in NAMESPACES or spec['namespace'] != NAMESPACES[spec['kind']]
                or type(spec['count']) is not int or spec['count'] < 1):
            raise ValueError('unknown metadata kind/namespace/count')
        if target in targets or target.is_relative_to(archive) or archive.is_relative_to(target):
            raise ValueError('duplicate or overlapping metadata/archive paths')
        descriptor(spec['before']); targets.add(target); specs.append(spec)
    if not specs:
        raise ValueError('no metadata databases selected')
    sources = read_reference(path.parent, plan['source_identities'])
    work = (path.parent / (path.stem + '.work')).resolve()
    if not isinstance(sources, dict):
        raise ValueError('source identities must be keyed by dataset-relative run')
    def isolated(source_root):
        if (archive.is_relative_to(source_root) or source_root.is_relative_to(archive)
                or work.is_relative_to(source_root) or source_root.is_relative_to(work)
                or any(target.is_relative_to(source_root) for target in targets)):
            raise ValueError('migration archive/staging/metadata must be separate from every raw source tree')
    for raw in sources:
        source_root = member(dataset, raw)
        isolated(source_root)
    containers = {}
    if plan.get('containers') is not None:
        value = read_reference(path.parent, plan['containers'])
        if isinstance(value, dict) and value.get('schema') == 'ehk-sqlite-repair-catalog/v1':
            values = value['repairs']
        elif isinstance(value, list):
            values = value
        else:
            raise ValueError('expected an explicit audited before/after container list')
        for value in values:
            name = relative(value['database'])
            if name in containers:
                raise ValueError('duplicate audited container')
            isolated(member(dataset, name).parent)
            descriptor(value['before']['main']); descriptor(value['before']['wal']); descriptor(value['after']['main'])
            containers[name] = value
    profiles = plan.get('profile_roots', {})
    if not isinstance(profiles, dict) or any(not isinstance(k, str) or not k for k in profiles):
        raise ValueError('invalid explicit profile roots')
    for value in profiles.values():
        member(dataset, value)
    return dict(plan=plan, plan_path=path, dataset=dataset, archive=archive, specs=specs, sources=sources,
                containers=containers, old_roots=old_roots, profiles=profiles, plan_sha256=sha(data),
                work=work)


def portable_raw(path):
    if not path.is_dir():
        raise ValueError('raw source directory is missing: ' + str(path))
    for item in path.rglob('*-wal'):
        if any(p.startswith('._') or p in ('__MACOSX', '.DS_Store') for p in item.relative_to(path).parts):
            continue
        if item.is_file() and item.stat().st_size:
            raise ValueError('raw must already be sealed without a nonempty WAL: ' + str(item))
    for item in path.rglob('*.msgpack*'):
        if any(p.startswith('._') or p in ('__MACOSX', '.DS_Store') for p in item.relative_to(path).parts):
            continue
        if not re.fullmatch(r'(?:snapshot-.+|checkpoint-[0-9]+)\.msgpack(?:\.lz4)?', item.name):
            continue
        encoded = item.read_bytes()
        if item.suffix == '.lz4':
            payload, consumed = lz4.frame.decompress(encoded, return_bytes_read=True)
            if consumed != len(encoded):
                raise ValueError('unknown trailing checkpoint frame data')
        else:
            payload = encoded
        # Data stays an opaque byte blob. No model state or RNG is decoded.
        envelope = msgpack.unpackb(payload, raw=False, strict_map_key=False)
        if not isinstance(envelope, dict) or 'research' in envelope:
            raise ValueError('unknown recovery snapshot envelope')
        research = envelope.get('Research')
        if research is None:
            continue
        if not isinstance(research, dict) or not isinstance(research.get('Options'), dict):
            raise ValueError('unknown recovery options schema')
        options = research['Options']
        if options.keys() - {'ObserveAt', 'PolicyChange', 'ExposureTrace', 'TracePathBase', 'TraceStart'}:
            raise ValueError('unknown recovery path/options schema')
        if options.get('ExposureTrace'):
            if options.get('TracePathBase') != 'run':
                raise ValueError('normalize checkpoint trace locators before source metadata')
            if not member(path, options['ExposureTrace']).is_file():
                raise ValueError('run-relative checkpoint trace is missing')
    for job in (path / 'job.json', path.parent / '.jobs' / (path.name + '.json')):
        if not job.exists():
            continue
        value = strict_json(job.read_bytes())
        base = value.get('base_path')
        if (value.get('path_base') != 'job' or not isinstance(base, str) or not base
                or '\\' in base or ':' in base or Path(base).is_absolute()
                or (job.parent / base).resolve() != path.parent.resolve()):
            raise ValueError('normalize persistent job locators before source metadata')
        if value.get('exposure_trace'):
            member(path, value['exposure_trace'])


def current_sources(context):
    result = {}
    for raw, expected in context['sources'].items():
        root = member(context['dataset'], raw); portable_raw(root)
        if not expected.get('files'):
            raise ValueError('sealed-source migration requires a nonempty raw identity')
        portable_source(expected, context['dataset'] / 'owner.sqlite', raw=raw,
                        dataset=context['dataset'], old_roots=context['old_roots'])
        current = source_identity(root)
        if current.fingerprint != expected['fingerprint']:
            raise ValueError('raw content differs from the reviewed current source identity: ' + raw)
        result[raw] = json.loads(canonical(current))
    for name, container in context['containers'].items():
        path = member(context['dataset'], name); portable_raw(path.parent)
        if not matches(physical(path), container['after']['main']):
            raise ValueError('current main differs from the audited container: ' + name)
    return result


def prepare(context):
    sources, entries = current_sources(context), []
    for spec in context['specs']:
        path = member(context['dataset'], spec['path'])
        if not matches(physical(path), spec['before']):
            raise ValueError('metadata bytes differ from the reviewed before descriptor: ' + spec['path'])
        sidecars = []
        for suffix in ('-wal', '-journal'):
            sidecar = Path(str(path) + suffix)
            if sidecar.exists():
                info = physical(sidecar)
                if info['size']:
                    raise ValueError('unowned nonempty metadata journal: ' + str(sidecar))
                sidecars.append(dict(path=spec['path'] + suffix, before=info))
        # Inspect a verified, fixed byte image rather than an immutable view of
        # a live file which could change between schema/row queries.
        with tempfile.TemporaryDirectory(prefix='ehk-metadata-preview-') as temporary:
            snapshot = Path(temporary) / 'metadata.sqlite'
            shutil.copyfile(path, snapshot)
            if not matches(physical(snapshot), spec['before']):
                raise RuntimeError('metadata changed while copying its preview image')
            with immutable(snapshot) as connection:
                ordinary_metadata(connection); integrity(connection); before_state = database_state(connection)
                rows = connection.execute('SELECT namespace,key,body,updated_ns FROM documents ORDER BY namespace,key').fetchall()
        updated, selected, keys, scientific = [], 0, set(), hashlib.sha256()
        for namespace, key, body, timestamp in rows:
            if namespace != spec['namespace']:
                updated.append((namespace, key, body, timestamp)); continue
            newkey, value, invariant = transform(strict_json(body.encode('utf-8')), key, spec['kind'], path,
                sources, context['containers'], dataset=context['dataset'], old_roots=context['old_roots'], profile_roots=context['profiles'])
            if newkey in keys:
                raise ValueError('new ordinary document keys collide')
            keys.add(newkey); selected += 1
            scientific.update(canonical((key, invariant)).encode()); scientific.update(b'\n')
            updated.append((namespace, newkey, json.dumps(value, separators=(',', ':'), allow_nan=False), timestamp))
        if selected != spec['count']:
            raise ValueError('metadata namespace coverage differs from plan')
        digest = hashlib.sha256()
        for row in sorted(updated, key=lambda row: (row[0], row[1])):
            digest.update(canonical(row).encode()); digest.update(b'\n')
        after_state = {**before_state, 'rows_sha256': digest.hexdigest()}
        entries.append({**spec, 'before_state': before_state, 'after_state': after_state, 'rows': updated,
                        'before_sidecars': sidecars, 'scientific_sha256': scientific.hexdigest()})
    return dict(schema=SCHEMA, plan_sha256=context['plan_sha256'], entries=entries)


class Journal:
    """Offline intent log and verified originals; no application reads it."""
    def __init__(self, context):
        self.context = context
        self.path = context['work'] / 'journal.jsonl'
        self.events = []
        if self.path.exists():
            for line in self.path.read_bytes().splitlines():
                self.events.append(strict_json(line))

    def append(self, event):
        with self.path.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(event, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
            stream.flush(); os.fsync(stream.fileno())
        sync_directory(self.path.parent)
        self.events.append(event)

    def original(self, relative_path):
        return member(self.context['archive'], 'originals/' + relative(relative_path))

    def verify_original(self, relative_path, expected):
        original = self.original(relative_path)
        if not original.is_file() or not matches(physical(original), expected):
            raise RuntimeError('verified original missing or changed: ' + relative_path)

    def archive(self, relative_path, source, expected):
        destination = self.original(relative_path)
        directory(destination.parent)
        if destination.exists():
            if matches(physical(destination), expected):
                return
            prior = any(e.get('operation') == 'archive' and e.get('state') == 'prepared'
                        and e.get('path') == relative_path and e.get('expected') == expected for e in self.events)
            if not prior:
                raise RuntimeError('unknown original archive collision')
            # Only a durable, exact intent can own an interrupted original copy.
            with destination.open('rb') as partial, Path(source).open('rb') as actual:
                for data in iter(lambda: partial.read(1 << 20), b''):
                    if actual.read(len(data)) != data:
                        raise RuntimeError('interrupted original differs from source prefix')
            destination.unlink()
        self.append(dict(operation='archive', state='prepared', path=relative_path, expected=expected))
        with Path(source).open('rb') as actual, destination.open('xb') as original:
            shutil.copyfileobj(actual, original, 1 << 20); original.flush(); os.fsync(original.fileno())
        self.verify_original(relative_path, expected)
        sync_directory(destination.parent)
        self.append(dict(operation='archive', state='complete', path=relative_path, expected=expected))


def work_member(context, path):
    return member(context['work'], path)


def _sidecar_records(context, entry):
    return [dict(path=item['path'], before=item['before'],
                 original=(Path(context['plan']['archive']) / 'originals' / item['path']).as_posix())
            for item in entry['before_sidecars']]


def publish_one(context, journal, entry, *, failpoint=None):
    target = member(context['dataset'], entry['path'])
    sides = _sidecar_records(context, entry)
    prior = [e for e in journal.events if e.get('operation') == 'sqlite-update'
             and e.get('path') == entry['path'] and e.get('before') == entry['before']
             and e.get('after_state') == entry['after_state'] and e.get('sidecars') == sides]
    if not prior:
        for suffix in ('-wal', '-journal'):
            path = Path(str(target) + suffix)
            if path.exists() and path.stat().st_size:
                raise RuntimeError('nonempty metadata journal has no durable migration intent')
    connection = sqlite3.connect(target, timeout=5, isolation_level=None)
    try:
        if hasattr(sqlite3, 'SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE'):
            connection.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)
        connection.execute('PRAGMA busy_timeout=5000')
        connection.execute('PRAGMA synchronous=FULL')
        connection.execute('PRAGMA locking_mode=EXCLUSIVE')
        connection.execute('BEGIN EXCLUSIVE')
        ordinary_metadata(connection)
        current = database_state(connection)
        if current not in (entry['before_state'], entry['after_state']):
            raise RuntimeError('unknown current metadata logical state')
        if current == entry['after_state']:
            if not prior:
                raise RuntimeError('after state has no matching durable intent')
            journal.verify_original(entry['path'], entry['before'])
            for item in entry['before_sidecars']:
                journal.verify_original(item['path'], item['before'])
        else:
            if prior:
                journal.verify_original(entry['path'], entry['before'])
                for item in entry['before_sidecars']:
                    journal.verify_original(item['path'], item['before'])
            else:
                for suffix in ('-wal', '-journal'):
                    path = Path(str(target) + suffix)
                    if path.exists() and path.stat().st_size:
                        raise RuntimeError('nonempty unowned metadata journal appeared')
                if not matches(physical(target), entry['before']):
                    raise RuntimeError('metadata bytes changed after preparation')
                journal.archive(entry['path'], target, entry['before'])
                for item in entry['before_sidecars']:
                    staged = work_member(context, item['staged_copy'])
                    if not matches(physical(staged), item['before']):
                        raise RuntimeError('original empty sidecar copy changed')
                    journal.archive(item['path'], staged, item['before'])
            journal.append(dict(operation='sqlite-update', state='prepared', path=entry['path'],
                                before=entry['before'], after_state=entry['after_state'], sidecars=sides))
            connection.execute('DELETE FROM documents WHERE namespace=?', (entry['namespace'],))
            rows = [row for row in entry['rows'] if row[0] == entry['namespace']]
            connection.executemany('INSERT INTO documents(namespace,key,body,updated_ns) VALUES(?,?,?,?)', rows)
            if database_state(connection) != entry['after_state']:
                raise RuntimeError('transaction differs from the complete prepared logical state')
        connection.execute('COMMIT')
        if failpoint == 'crash-after-commit':
            os._exit(97)  # Private subprocess fault injection; never a CLI flag.
        if failpoint == 'after-commit':
            raise InterruptedError('injected after commit before checked seal')
        sealed = seal_connection(connection)
        if hasattr(sqlite3, 'SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE'):
            # The checked seal succeeded. Restore normal last-close cleanup so
            # the published metadata has the producer's ordinary sidecar state.
            connection.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, False)
    finally:
        if connection.in_transaction:
            connection.execute('ROLLBACK')
        connection.close()
    with immutable(target) as alone:
        integrity(alone)
        if database_state(alone) != entry['after_state']:
            raise RuntimeError('main alone differs from the complete prepared state')
    final = physical(target)
    journal.verify_original(entry['path'], entry['before'])
    for item in entry['before_sidecars']:
        journal.verify_original(item['path'], item['before'])
    if failpoint == 'before-complete':
        raise InterruptedError('injected before completion record')
    journal.append(dict(operation='sqlite-update', state='complete', path=entry['path'], before=entry['before'],
                        after=final, after_state=entry['after_state'], sidecars=sides, seal=sealed))
    return final


def apply(context):
    directory(context['work'])
    packet_path = work_member(context, 'packet.json')
    journal = Journal(context)
    stage_packet = False
    if packet_path.exists():
        data = packet_path.read_bytes(); packet = strict_json(data)
        if packet.get('plan_sha256') != context['plan_sha256']:
            raise RuntimeError('prepared packet has no matching durable plan intent')
        authenticated = any(e.get('operation') == 'prepare' and e.get('packet_sha256') == sha(data)
                            for e in journal.events)
        if authenticated:
            current_sources(context)
        elif not journal.events:
            # Interruption after the atomic packet write, before its first log
            # append cannot have published metadata. Reconstruct from strong
            # before hashes and accept only the identical complete packet.
            fresh = prepare(context)
            comparison = strict_json(canonical(packet).encode('utf-8'))
            for entry in comparison['entries']:
                for item in entry['before_sidecars']:
                    staged = item.pop('staged_copy', None)
                    if staged not in (None, 'sidecars/' + item['path']):
                        raise RuntimeError('unknown pre-intent sidecar staging reference')
            if canonical(comparison) != canonical(fresh):
                raise RuntimeError('unlogged packet differs from freshly reconstructed before state')
            packet, stage_packet = fresh, True
        else:
            raise RuntimeError('prepared packet has no matching durable plan intent')
    else:
        if journal.events:
            raise RuntimeError('migration journal exists without its prepared packet')
        packet, stage_packet = prepare(context), True
    if stage_packet:
        for entry in packet['entries']:
            for item in entry['before_sidecars']:
                source = member(context['dataset'], item['path'])
                path = 'sidecars/' + item['path']
                staged = work_member(context, path); directory(staged.parent)
                if not staged.exists():
                    with source.open('rb') as original, staged.open('xb') as target:
                        shutil.copyfileobj(original, target); target.flush(); os.fsync(target.fileno())
                if not matches(physical(staged), item['before']):
                    raise RuntimeError('empty original sidecar changed before staging')
                sync_directory(staged.parent)
                item['staged_copy'] = path
        atomic_json(packet_path, packet)
        journal.append(dict(operation='prepare', state='complete', plan_sha256=context['plan_sha256'],
                            packet_sha256=sha(packet_path.read_bytes())))
    results = [dict(path=entry['path'], after=publish_one(context, journal, entry)) for entry in packet['entries']]
    return dict(status='complete', databases=len(results), files=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--apply', action='store_true', help='archive originals and transactionally publish metadata')
    args = parser.parse_args(argv)
    context = load_plan(args.plan, args.dataset)
    if args.apply:
        result = apply(context)
    else:
        packet = prepare(context)
        result = dict(status='dry-run', databases=len(packet['entries']),
                      documents=sum(entry['count'] for entry in packet['entries']),
                      plan_sha256=context['plan_sha256'], dataset_changed=False)
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return result


if __name__ == '__main__':
    main()
