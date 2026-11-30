"""Adaptive first-epoch acquisition using tiny, mocked native products only."""
from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from common.io.json import atomic_json, sha
from ehk.micro.bridge_collection import assert_collection_idle
from experiments.paper.reposting.natural_evolution import study


class NativeFixture:
    """The public metadata contract without loading a solver or raw trajectory."""
    def __init__(self, directory, *, verify_files=True):
        self.directory = Path(directory).resolve()
        self.metadata = json.loads((self.directory / 'metadata.json').read_text(encoding='utf-8'))
        self.population = self.metadata['population']
        self.source_max_step = self.metadata['source_max_step']
        self.selection = self.metadata['resolved_selection']
        if verify_files:
            for name, expected in self.metadata['files'].items():
                path = self.directory / name
                if path.stat().st_size != expected['bytes'] or sha(path) != expected['sha256']:
                    raise ValueError('mock native payload changed')

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def summaries(self, **filters):
        if filters.get('channel') != 'U' or filters.get('side') is not None or filters.get('scope') not in ('union', 'pair'):
            raise AssertionError('Discovery must request U union/pair any-side summaries only')
        return iter(self.metadata['fixture_summaries'][filters['scope']])


def epoch(start, end, reason='analysis_horizon', number=1):
    return dict(start=start, end=end, epoch=number, group_ids=[0, 0], reason=reason)


class PrefixTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.task = dict(id='data2__run', source_fingerprint='source-fingerprint', terminal_step=5000,
                         source=str(self.root / 'source'), metadata={},
                         alpha=.03, q=.01, p=0., policy='OpinionM9', history=0)
        self.acquisition = dict(method='first_union_epoch_prefix', initial_end=512,
                                max_epoch_age=256, closure_lookahead=1)
        self.manifest = dict(study_id='fixed-study', runtime=dict(binary='unused-probe'), protocol=dict(
            acquisition=self.acquisition, max_step=None, horizons=[64, 128, 256],
            native_options=dict(groups=dict(bandwidth=.01), bridges=dict(branch_sides=True, stop_at_contact=False)),
            collection=dict(profile='lifecycle', channels=['U', 'O', 'P', 'S'],
                            scopes=['union', 'pair'], products=['summaries', 'series', 'episodes'])))
        self.measured = []
        self.world = lambda end: [epoch(20, end)]
        self.pair_world = None
        self.reader_patch = patch('ehk.bridges.Reader', NativeFixture)
        self.source_patch = patch.object(study, '_source_unchanged')
        self.collect_patch = patch.object(study, 'collect_saved_run', side_effect=self.write_native)
        for item in (self.reader_patch, self.source_patch, self.collect_patch):
            item.start()
            self.addCleanup(item.stop)

    def write_native(self, source, directory, metadata, *, binary, options, collection, identity, end, client=None):
        self.measured.append((end, collection, client))
        directory = Path(directory)
        directory.mkdir(parents=True)
        payload = directory / 'results.sqlite'
        payload.write_bytes(('tiny mock native payload ' + str(end)).encode())
        atomic_json(directory / 'metadata.json', dict(
            population=500, source_max_step=self.task['terminal_step'],
            user_metadata=identity, resolved_selection=collection,
            analysis=dict(group_options=options['groups'], bridge_options=options['bridges']),
            first_step=0, last_step=end, observations=end + 1, sampled=False,
            run_metadata=metadata, source_compatibility='legacy_header_actor',
            fixture_summaries=dict(union=self.world(end), pair=[dict(row, group_ids=[1, 2])
                for row in (self.world(end) if self.pair_world is None else self.pair_world(end))]),
            files={'results.sqlite': dict(bytes=payload.stat().st_size, sha256=sha(payload))}))
        return {}

    def discover(self):
        return study._discover_prefix(self.root, self.manifest, self.task, client='shared-client')

    def test_summary_only_prefix_and_one_frame_lookahead(self):
        certificate, digest = self.discover()
        self.assertEqual(certificate['collection_end'], 277)
        self.assertEqual(certificate['reason'], 'epoch_windows_covered')
        self.assertEqual([row[0] for row in self.measured], [512])
        self.assertEqual(self.measured[0][1], study._DISCOVERY_COLLECTION)
        self.assertEqual(self.measured[0][2], 'shared-client')
        self.assertEqual(digest, sha(self.root / 'discovery/data2__run/discovery.json'))

    def test_naturally_closed_first_epoch_stops_without_waiting_for_256(self):
        self.world = lambda end: [epoch(50, 80, 'pair_reference_changed')]
        certificate, _ = self.discover()
        self.assertEqual(certificate['collection_end'], 81)
        self.assertEqual(certificate['reason'], 'first_epochs_closed')

    def test_zero_length_first_epoch_is_not_replaced(self):
        self.world = lambda end: [epoch(8, 8, 'pair_reference_changed'), epoch(8, end, number=2)]
        certificate, _ = self.discover()
        self.assertEqual(certificate['first_union']['epoch'], 1)
        self.assertEqual(certificate['first_pair']['epoch'], 1)
        self.assertEqual(certificate['collection_end'], 9)

    def test_late_epoch_requires_doubling_until_its_age_is_supported(self):
        self.world = lambda end: [] if end < 900 else [epoch(900, end)]
        certificate, _ = self.discover()
        self.assertEqual([row[0] for row in self.measured], [512, 1024, 2048])
        self.assertEqual(certificate['collection_end'], 1157)

    def test_smoke_cap_and_no_epoch_are_preserved(self):
        self.manifest['protocol']['max_step'] = 512
        self.world = lambda end: []
        certificate, _ = self.discover()
        self.assertEqual(certificate['collection_end'], 512)
        self.assertEqual(certificate['reason'], 'no_epoch_at_cap')
        self.assertIsNone(certificate['first_union'])
        self.assertIsNone(certificate['first_pair'])

    def test_short_source_and_zero_source_never_exceed_their_cap(self):
        for terminal in (0, 100):
            with self.subTest(terminal=terminal):
                self.task = dict(self.task, id='source' + str(terminal), terminal_step=terminal)
                self.world = lambda end: []
                certificate, _ = self.discover()
                self.assertEqual(certificate['collection_end'], terminal)
                self.assertEqual(certificate['attempts'][0]['limit'], terminal)

    def test_terminal_record_reason_is_not_misclassified_as_natural_closure(self):
        self.task['terminal_step'] = 200
        self.world = lambda end: [epoch(180, end, 'record_end')]
        certificate, _ = self.discover()
        self.assertEqual(certificate['collection_end'], 200)
        self.assertEqual(certificate['reason'], 'source_cap')

    def test_certificate_reuse_does_not_recollect_or_rehash_probe_payloads(self):
        certificate, digest = self.discover()
        with patch.object(study, 'sha', wraps=sha) as hashing:
            recovered, recovered_digest = self.discover()
        self.assertEqual((recovered, recovered_digest), (certificate, digest))
        self.assertEqual(len(self.measured), 1)
        self.assertNotIn('results.sqlite', {Path(call.args[0]).name for call in hashing.call_args_list})

    def test_modified_probe_stat_and_certificate_endpoint_are_rejected(self):
        self.discover()
        certificate_path = self.root / 'discovery/data2__run/discovery.json'
        value = json.loads(certificate_path.read_text())
        value['collection_end'] = 278
        atomic_json(certificate_path, value)
        with self.assertRaisesRegex(ValueError, 'endpoint certificate'):
            self.discover()
        value['collection_end'] = 277
        atomic_json(certificate_path, value)
        payload = self.root / 'discovery/data2__run/probe512/results.sqlite'
        payload.write_bytes(payload.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'payload stat changed'):
            self.discover()

    def test_completed_probe_survives_interruption_and_partial_probe_is_retired(self):
        self.world = lambda end: [epoch(400, end)]
        original = self.write_native
        def interrupted(source, directory, metadata, **kwargs):
            if kwargs['end'] == 1024:
                Path(directory).mkdir(parents=True)
                (Path(directory) / 'unfinished').write_text('keep this evidence')
                raise RuntimeError('interrupted before native publication')
            return original(source, directory, metadata, **kwargs)
        with patch.object(study, 'collect_saved_run', side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                self.discover()
        certificate, _ = self.discover()
        self.assertEqual([row[0] for row in self.measured], [512, 1024])
        self.assertEqual(certificate['collection_end'], 657)
        retired = list((self.root / 'retired_attempts').glob('*/unfinished'))
        self.assertEqual(len(retired), 1)
        self.assertEqual(retired[0].read_text(), 'keep this evidence')

    def test_final_collection_binds_endpoint_and_discovery_digest(self):
        certificate, digest = self.discover()
        directory = self.root / 'runs/data2__run'
        self.write_native(Path(self.task['source']), directory, {}, binary='unused-probe',
            options=self.manifest['protocol']['native_options'], collection=self.manifest['protocol']['collection'],
            identity=study._native_identity(self.manifest, self.task, collection_end=certificate['collection_end'],
                                            discovery_sha256=digest), end=certificate['collection_end'])
        with NativeFixture(directory) as store:
            study.validate_native_collection(store, self.manifest, self.task, study=self.root)
            store.metadata['user_metadata']['discovery_sha256'] = 'changed'
            with self.assertRaisesRegex(ValueError, 'bound to this study'):
                study.validate_native_collection(store, self.manifest, self.task, study=self.root)

    def test_final_natural_closure_requires_lookahead_evidence(self):
        self.world = lambda end: [epoch(50, 80, 'pair_reference_changed')]
        certificate, digest = self.discover()
        directory = self.root / 'runs/data2__run'
        self.write_native(Path(self.task['source']), directory, {}, binary='unused-probe',
            options=self.manifest['protocol']['native_options'], collection=self.manifest['protocol']['collection'],
            identity=study._native_identity(self.manifest, self.task, collection_end=81, discovery_sha256=digest), end=81)
        with NativeFixture(directory) as store:
            study.validate_native_collection(store, self.manifest, self.task)
            store.metadata['fixture_summaries']['union'][0]['reason'] = 'analysis_horizon'
            with self.assertRaisesRegex(ValueError, 'naturally observed epoch closure'):
                study.validate_native_collection(store, self.manifest, self.task)

    def test_native_source_compatibility_and_scientific_metadata_are_checked(self):
        self.manifest['protocol']['source_compatibility'] = 'legacy_header_actor'
        self.task['metadata'] = dict(HKParams=dict(Influence=.03), PostRetainCount=0,
                                     RecsysFactoryType='OpinionM9')
        self.discover()
        path = self.root / 'discovery/data2__run/probe512'
        with NativeFixture(path) as native:
            identity = study._native_identity(self.manifest, self.task, stage='discovery', collection_end=512)
            study._validate_native(native, self.manifest, self.task, selection=study._DISCOVERY_COLLECTION,
                                   expected_end=512, identity=identity)
            native.metadata['source_compatibility'] = ''
            with self.assertRaisesRegex(ValueError, 'actor-reading protocol'):
                study._validate_native(native, self.manifest, self.task, selection=study._DISCOVERY_COLLECTION,
                                       expected_end=512, identity=identity)
            native.metadata['source_compatibility'] = 'legacy_header_actor'
            native.metadata['run_metadata']['HKParams']['Influence'] = .1
            with self.assertRaisesRegex(ValueError, 'run metadata differs'):
                study._validate_native(native, self.manifest, self.task, selection=study._DISCOVERY_COLLECTION,
                                       expected_end=512, identity=identity)

    def test_compute_reuses_one_client_for_discovery_and_final_collection(self):
        with patch.object(study, 'collection_client', return_value=nullcontext('one-client')):
            result = study._compute_native(self.task, study=self.root, manifest=self.manifest)
        self.assertEqual([row[0] for row in self.measured], [512, 277])
        self.assertEqual({row[2] for row in self.measured}, {'one-client'})
        self.assertEqual(result['collection_end'], 277)
        self.assertEqual(result['status'], 'complete')

    def test_first_pair_window_survives_an_earlier_union_reference_change(self):
        self.world = lambda end: [epoch(400, 450, 'pair_reference_changed')]
        self.pair_world = lambda end: [epoch(400, end)]
        certificate, _ = self.discover()
        self.assertEqual([row[0] for row in self.measured], [512, 1024])
        self.assertEqual(certificate['first_union']['end'], 450)
        self.assertEqual(certificate['first_pair']['end'], 1024)
        self.assertEqual(certificate['collection_end'], 657)

    def test_busy_native_partial_collection_is_never_renamed(self):
        directory = self.root / 'discovery/data2__run/probe512'
        directory.mkdir(parents=True)
        (directory / 'unfinished').write_text('owned by another native process')
        with patch.object(study, 'assert_collection_idle', side_effect=RuntimeError('Native collection is still active')):
            with self.assertRaisesRegex(RuntimeError, 'still active'):
                self.discover()
        self.assertTrue((directory / 'unfinished').exists())
        self.assertFalse((self.root / 'retired_attempts').exists())

    def test_idle_lock_probe_does_not_create_write_or_delete_lock_bytes(self):
        directory = self.root / 'idle'
        directory.mkdir()
        assert_collection_idle(directory)
        self.assertEqual(list(directory.iterdir()), [])
        lock = directory / '.collection.lock'
        lock.write_bytes(b'')
        before = lock.stat().st_mtime_ns
        assert_collection_idle(directory)
        self.assertEqual(lock.read_bytes(), b'')
        self.assertEqual(lock.stat().st_mtime_ns, before)


if __name__ == '__main__':
    unittest.main()
