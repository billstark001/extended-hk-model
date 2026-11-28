"""Frozen selection and authentication failures without reading research volumes."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgpack

from common.io.json import atomic_json, fingerprint
from common.storage.documents import DocumentStore
from ehk.metrics.protocol import metric_protocol
from experiments.paper.bridge_dynamics import design, study


class DesignTests(unittest.TestCase):
    def test_six_points_use_all_original_replicates_and_full_factorial(self):
        rows = design.coordinates('six_point')
        self.assertEqual(len(rows), 576)
        self.assertEqual(len({row['id'] for row in rows}), 576)
        self.assertEqual({row['replicate'] for row in rows}, set(range(12)))
        self.assertEqual({(row['alpha'], row['q']) for row in rows}, set(design.POINTS))
        self.assertIn('data2__s_grad_sim0_rw1_dc2_rt0_op0', {row['id'] for row in rows})
        self.assertEqual(len(design.coordinates('smoke')), 24)
        self.assertEqual(design.DESIGNS.select('smoke')[0].max_step, 512)
        with self.assertRaises(ValueError):
            design.coordinates('unregistered')

    def test_source_certification_checks_params_completion_and_changed_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = design.coordinates('smoke')[0]
            source = root / 'data/data2/run' / task['run_id']
            source.mkdir(parents=True)
            (source / 'snapshot-1.msgpack').write_bytes(msgpack.packb(dict(DynamicsType='HK',
                Data=msgpack.packb(dict(CurStep=4, Opinions=[0.] * 500)))))
            (source / 'finished-1.msgpack').write_bytes(msgpack.packb(True))
            files = design.observed_source(source)
            metadata = dict(UniqueName=task['run_id'], DynamicsType='HK', NodeCount=500,
                RecsysFactoryType=task['policy'], PostRetainCount=0,
                HKParams=dict(Tolerance=.45, Influence=task['alpha'], RewiringRate=task['q'], RepostRate=task['p']))
            row = dict(complete=True, stale=False, mode='gradation', metric_revision=6,
                       endpoint_complement=True, protocol=dict(metrics={}),
                       metadata=metadata, step=3, pathway_integral=.7,
                       source=dict(files=files, fingerprint=fingerprint(files)))
            # Canonical serialization owns dataclass wire details.
            from common.io.json import canonical
            row['protocol']['metrics'] = json.loads(canonical(metric_protocol(endpoint_complement=True)))
            database = root / 'primary.sqlite'
            with DocumentStore(database) as store:
                key = fingerprint(['analysis', 'original-data2', task['run_id']])
                store.put(design.PRIMARY_NAMESPACE, key, row)
                authenticated = design.authenticate_task(task, root / 'data', store, 'analysis', database)
                self.assertEqual(authenticated['pathway'], 'SbP')
                self.assertEqual(authenticated['terminal_step'], 3)
                (source / 'finished-1.msgpack').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'Physical source'):
                    design.authenticate_task(task, root / 'data', store, 'analysis', database)
                (source / 'finished-1.msgpack').unlink()
                row['metadata']['HKParams']['Influence'] = .9
                store.put(design.PRIMARY_NAMESPACE, key, row)
                with self.assertRaisesRegex(ValueError, 'parameters differ'):
                    design.authenticate_task(task, root / 'data', store, 'analysis', database)

    def test_manifest_tampering_and_output_overlap_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            value = dict(schema=1, tasks=[dict(id='one')])
            value['manifest_sha256'] = fingerprint(value)
            atomic_json(root / 'study.json', value)
            self.assertEqual(len(design.load_manifest(root)['tasks']), 1)
            value['tasks'].append(dict(id='two'))
            atomic_json(root / 'study.json', value)
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                design.load_manifest(root)
            for output, source in ((root, root), (root / 'output', root), (root, root / 'source')):
                with self.assertRaisesRegex(ValueError, 'overlap'):
                    study._separate(output, source)

    def test_failure_receipt_preserves_selected_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = dict(id='one', source_fingerprint='frozen')
            manifest = dict(study_id='study')
            with patch.object(study, '_compute_native', side_effect=ValueError('changed source')):
                with self.assertRaisesRegex(ValueError, 'changed source'):
                    study._compute(task, study=root, manifest=manifest)
            value = json.loads((root / 'runs/one/completion.json').read_text())
            self.assertEqual(value['status'], 'failed')
            self.assertEqual(value['source_fingerprint'], 'frozen')

    def test_resume_limit_advances_past_cached_tasks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tasks = [dict(id=name) for name in ('one', 'two', 'three')]
            manifest = dict(study_id='study', profile='smoke', tasks=tasks)
            done = set()
            def result(directory, selected, task, **kwargs):
                return dict(status='complete') if task['id'] in done else None
            def compute(task, **kwargs):
                done.add(task['id'])
                return dict(status='complete')
            with patch.object(study, 'load_manifest', return_value=manifest), \
                 patch.object(study, '_check_binding'), patch.object(study, 'completion', side_effect=result), \
                 patch.object(study, '_compute', side_effect=compute):
                study.collect(root, workers=1, limit=1)
                self.assertEqual(done, {'one'})
                study.collect(root, workers=1, resume=True, limit=1)
                self.assertEqual(done, {'one', 'two'})

    def test_native_group_config_and_horizon_are_authenticated(self):
        task = dict(id='one', source_fingerprint='source', terminal_step=20)
        options = dict(groups=dict(bandwidth=.01), bridges=dict(branch_sides=True))
        protocol = dict(native_options=options, max_step=10,
                        collection=dict(channels=['U'], scopes=['union'], products=['episodes']))
        manifest = dict(study_id='study', protocol=protocol)
        native = dict(user_metadata=dict(study_id='study', task_id='one', source_fingerprint='source'),
                      analysis=dict(group_options=options['groups'], bridge_options=options['bridges']),
                      first_step=0, last_step=10, observations=11, sampled=False)
        store = SimpleNamespace(metadata=native, population=500, source_max_step=20, selection=protocol['collection'])
        study.validate_native_collection(store, manifest, task)
        native['analysis']['group_options'] = dict(bandwidth=.02)
        with self.assertRaisesRegex(ValueError, 'group configuration'):
            study.validate_native_collection(store, manifest, task)
        native['analysis']['group_options'] = options['groups']
        native['observations'] = 10
        with self.assertRaisesRegex(ValueError, 'horizon'):
            study.validate_native_collection(store, manifest, task)

    def test_owned_output_alias_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'study').mkdir()
            (root / 'outside').mkdir()
            try:
                (root / 'study/runs').symlink_to(root / 'outside', target_is_directory=True)
            except OSError as error:
                self.skipTest(str(error))
            with self.assertRaisesRegex(ValueError, 'alias|junction'):
                study._run_directory(root / 'study', dict(id='one'))

    def test_only_frozen_unavailable_is_skipped_after_explicit_acknowledgement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = dict(id='unavailable', source_fingerprint='', preparation_status='failed',
                        preparation_error='missing certified input')
            manifest = dict(study_id='study', profile='smoke', tasks=[task])
            with patch.object(study, 'load_manifest', return_value=manifest), patch.object(study, '_check_binding'), \
                 patch.object(study, '_compute', side_effect=AssertionError('must not start native measurement')):
                with self.assertRaisesRegex(ValueError, '--skip-unavailable'):
                    study.collect(root)
                result = study.collect(root, skip_unavailable=True)
                self.assertEqual(result['unavailable'], 1)
                stored = study.completion(root, manifest, task)
                self.assertFalse(stored['native_measurement_started'])
                stored['error'] = 'different error'
                atomic_json(root / 'runs/unavailable/completion.json', stored)
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    study.completion(root, manifest, task)


if __name__ == '__main__':
    unittest.main()
