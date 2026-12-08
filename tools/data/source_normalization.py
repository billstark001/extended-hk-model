"""Pure transformations for the v1 sealed-source metadata migration.

This module is an offline tool, not an input reader or a runtime compatibility
channel. Callers must independently verify raw conversion proofs and current
content before publishing the transformed ordinary documents.
"""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import re

from common.io.json import fingerprint
from common.storage.documents import decode_document, encode_document
from ehk.domain import InputIdentity, parse_dataclass, parse_metadata
from ehk.analysis.records import StatisticsStore
from experiments.paper.mechanisms.pathway_formation.contracts import ArmMeasurement, arm_identity_key
from experiments.paper.mechanisms.pathway_formation.study import put_arm_measurement

STATS = 'ehk-paper-statistics-v3'
CONTROLS = 'controls.arm_metrics'
COLLECTION = 'metric_comparison.paths'
NAMESPACES = {'statistics': STATS, 'controls': CONTROLS, 'collection': COLLECTION}


def relative(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value:
        raise ValueError('expected a canonical POSIX relative path')
    path = PurePosixPath(value)
    if path.is_absolute() or any(x in ('.', '..') for x in value.split('/')) or path.as_posix() != value:
        raise ValueError('noncanonical or escaping migration path')
    return value


def member(root, value):
    relative(value)
    root = Path(root).resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError('migration member escapes its declared owner')
    return path


def source_owner(value, owner, *, dataset, old_roots=()):
    if not isinstance(value, str) or not value:
        raise ValueError('source locator must be nonempty text')
    root = Path(dataset).resolve()
    text = value.replace('\\', '/')
    for prefix in (*old_roots, root.as_posix()):
        prefix = prefix.rstrip('/')
        if text == prefix or text.startswith(prefix + '/'):
            suffix = text[len(prefix):].lstrip('/')
            return member(root, suffix).relative_to(root).as_posix()
    path = Path(text)
    # Foreign drive/Unix mounts must be declared, never treated as cwd-relative.
    if (re.match(r'^[A-Za-z]:/', text) or text.startswith('/')) and not path.is_absolute():
        raise ValueError('foreign source mount requires an explicit old_root')
    if path.is_absolute():
        try:
            suffix = path.relative_to(root).as_posix()
        except ValueError as error:
            raise ValueError('absolute source mount requires an explicit old_root') from error
        return member(root, suffix).relative_to(root).as_posix()
    path = (Path(owner).parent / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError('source locator escapes this dataset')
    return relative(path.relative_to(root).as_posix())


def portable_source(source, owner, *, raw, dataset, old_roots=()):
    value = json.loads(json.dumps(source))
    if not isinstance(value, dict) or set(value) != {'directory', 'files', 'fingerprint', 'identity_method'}:
        raise ValueError('expected the ordinary InputIdentity schema')
    if not isinstance(value['files'], list):
        raise ValueError('ordinary source files must be a list')
    relative(raw)
    if source_owner(value['directory'], owner, dataset=dataset, old_roots=old_roots) != raw:
        raise ValueError('new source locator differs from its raw owner key')
    paths = []
    for item in value['files']:
        if not isinstance(item, dict) or set(item) != {'path', 'size', 'mtime_ns', 'sha256'}:
            raise ValueError('expected the ordinary FileIdentity schema')
        relative(item['path'])
        if type(item['size']) is not int or item['size'] < 0 or type(item['mtime_ns']) is not int:
            raise ValueError('invalid ordinary source size/timestamp')
        if not isinstance(item['sha256'], str) or re.fullmatch('[0-9a-f]{64}', item['sha256']) is None:
            raise ValueError('invalid ordinary source SHA256')
        paths.append(item['path'])
    if len(paths) != len(set(paths)) or paths != sorted(paths):
        raise ValueError('ordinary source members must be unique and sorted')
    if value['fingerprint'] != fingerprint([(x['path'], x['size'], x['sha256']) for x in value['files']]):
        raise ValueError('ordinary source fingerprint is inconsistent')
    if value['identity_method'] != 'sha256-content-v2; directory and mtime_ns are provenance only':
        raise ValueError('expected ordinary content-v2 source identity')
    # Both locations are members of the explicitly selected dataset. This path
    # does not consult ambient catalogs or mount registries.
    value['directory'] = Path(os.path.relpath(member(dataset, raw), Path(owner).parent)).as_posix()
    return value


def projection(value, kind):
    result = json.loads(json.dumps(value))
    if kind == 'statistics':
        result.pop('source'); result.pop('task_fingerprint')
    elif kind == 'controls':
        result['identity'].pop('source')
    elif kind == 'collection':
        result['raw_sha256'].pop('events.db')
        result['raw_sha256'].pop('events.db-wal', None)
    else:
        raise ValueError('unknown metadata document kind')
    return fingerprint(result)


class OwnerProxy:
    """Capture the normal writer boundary without opening a staging database."""
    def __init__(self, owner):
        self.path, self.saved = Path(owner), None

    def put(self, namespace, key, record):
        self.saved = namespace, key, encode_document(record)


def transform(value, key, kind, owner, sources, containers, *, dataset, old_roots=(), profile_roots=None):
    """Normalize known input fields, retaining all scientific values/provenance.

    ``sources`` contains verified current InputIdentity dictionaries keyed by
    dataset-relative run. ``containers`` supplies the separately audited exact
    before/after container descriptors for collection dependencies.
    """
    owner = Path(owner)
    invariant = projection(value, kind)
    result = json.loads(json.dumps(value))
    locate = lambda text: source_owner(text, owner, dataset=dataset, old_roots=old_roots)
    current = lambda raw: portable_source(sources[raw], owner, raw=raw, dataset=dataset, old_roots=old_roots)
    if kind == 'statistics':
        if key != StatisticsStore._key(value['name'], value['origin'], value['analysis_id']):
            raise ValueError('unexpected statistics key')
        old = parse_dataclass(InputIdentity, value['source'])
        requested = parse_metadata(value['requested_metadata'])
        if fingerprint((requested, old)) != value['task_fingerprint']:
            raise ValueError('unrecognized historical task fingerprint')
        result['source'] = current(locate(value['source']['directory']))
        result['task_fingerprint'] = fingerprint((requested, result['source']['fingerprint']))
        newkey = key
    elif kind == 'controls':
        if fingerprint(value['identity']) != key:
            raise ValueError('unexpected historical control key')
        raw = locate(value['identity']['source']['directory'])
        result['identity']['source'] = current(raw)
        record = parse_dataclass(ArmMeasurement, decode_document(result))
        proxy = OwnerProxy(owner)
        newkey = put_arm_measurement(proxy, record)
        namespace, captured, result = proxy.saved
        if namespace != CONTROLS or captured != newkey or newkey != arm_identity_key(record.identity):
            raise RuntimeError('ordinary control writer returned an inconsistent key')
        if result['identity']['source']['directory'] != current(raw)['directory']:
            raise ValueError('ambient location configuration changed the ordinary owner-relative locator')
    elif kind == 'collection':
        identity = value['identity']
        if fingerprint(identity) != key or identity['profile'] not in (profile_roots or {}):
            raise ValueError('unrecognized collection identity/profile')
        root = relative(profile_roots[identity['profile']])
        raw = root + '/' + relative(identity['raw_record'])
        container = containers[raw + '/events.db']
        oldmap = value['raw_sha256']
        if (oldmap.get('events.db') != container['before']['main']['sha256'] or
                oldmap.get('events.db-wal') != container['before']['wal']['sha256']):
            raise ValueError('collection does not authenticate its exact original container')
        result['raw_sha256']['events.db'] = container['after']['main']['sha256']
        del result['raw_sha256']['events.db-wal']
        newkey = key
    else:
        raise ValueError('unknown metadata kind')
    if projection(result, kind) != invariant:
        raise RuntimeError('scientific values or historical provenance changed')
    return newkey, result, invariant
