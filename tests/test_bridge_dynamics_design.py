"""Frozen selection and authentication failures without reading research volumes."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgpack

from common.io.json import atomic_json, canonical, fingerprint
from common.io.references import resolve_path
from common.storage.documents import DocumentStore
from ehk.metrics.protocol import metric_protocol
from experiments.paper.reposting.natural_evolution import design, study


def certified_source(task, source, *, origin=None, analysis_id="analysis"):
    """Small real archive and adopted-protocol primary record, without native work."""
    source.mkdir(parents=True)
    (source / "snapshot-1.msgpack").write_bytes(
        msgpack.packb(dict(DynamicsType="HK", Data=msgpack.packb(dict(CurStep=4, Opinions=[0.0] * 500))))
    )
    (source / "finished-1.msgpack").write_bytes(msgpack.packb(True))
    files = design.observed_source(source)
    metadata = dict(
        UniqueName=task["run_id"],
        DynamicsType="HK",
        NodeCount=500,
        RecsysFactoryType=task["policy"],
        PostRetainCount=0,
        HKParams=dict(Tolerance=0.45, Influence=task["alpha"], RewiringRate=task["q"], RepostRate=task["p"]),
    )
    return dict(
        complete=True,
        stale=False,
        mode="gradation",
        metric_revision=6,
        name=task["run_id"],
        origin="original-" + task["dataset"] if origin is None else origin,
        analysis_id=analysis_id,
        endpoint_complement=True,
        protocol=dict(metrics=json.loads(canonical(metric_protocol(endpoint_complement=True)))),
        metadata=metadata,
        step=3,
        pathway_integral=0.7,
        source=dict(files=files, fingerprint=fingerprint(files)),
    )


class DesignTests(unittest.TestCase):
    def test_six_points_use_all_original_replicates_and_full_factorial(self):
        rows = design.coordinates("six_point")
        self.assertEqual(len(rows), 576)
        self.assertEqual(len({row["id"] for row in rows}), 576)
        self.assertEqual({row["replicate"] for row in rows}, set(range(12)))
        self.assertEqual({(row["alpha"], row["q"]) for row in rows}, set(design.POINTS))
        self.assertIn("data2__s_grad_sim0_rw1_dc2_rt0_op0", {row["id"] for row in rows})
        self.assertEqual(len(design.coordinates("smoke")), 24)
        self.assertEqual(design.DESIGNS.select("smoke")[0].max_step, 512)
        with self.assertRaises(ValueError):
            design.coordinates("unregistered")

    def test_default_dataset_is_unchanged_and_other_archives_have_independent_ids(self):
        default = design.coordinates("six_point")
        self.assertEqual(default, design.coordinates("six_point", dataset="data2"))
        expected_names = {row["run_id"] for row in default}
        identities = {row["id"] for row in default}
        for dataset in ("data1", "data3", "archive-2026.v2"):
            with self.subTest(dataset=dataset):
                rows = design.coordinates("six_point", dataset=dataset)
                self.assertEqual(len(rows), 576)
                self.assertEqual({row["run_id"] for row in rows}, expected_names)
                self.assertEqual({row["dataset"] for row in rows}, {dataset})
                self.assertTrue(all(row["id"] == dataset + "__" + row["run_id"] for row in rows))
                self.assertFalse(identities & {row["id"] for row in rows})
                identities.update(row["id"] for row in rows)
        for dataset in ("", " ", "../data2", ".", "..", "/absolute", "C:/archive", "a/b", "a\\b", "a:b", "trailing "):
            with self.subTest(dataset=dataset), self.assertRaises((ValueError, TypeError)):
                design.coordinates("smoke", dataset=dataset)

    def test_source_certification_checks_params_completion_and_changed_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = design.coordinates("smoke")[0]
            source = root / "data/data2/run" / task["run_id"]
            row = certified_source(task, source)
            database = root / "primary.sqlite"
            with DocumentStore(database) as store:
                key = fingerprint(["analysis", "original-data2", task["run_id"]])
                store.put(design.PRIMARY_NAMESPACE, key, row)
                authenticated = design.authenticate_task(task, root / "data", store, "analysis", database)
                self.assertEqual(authenticated["pathway"], "SbP")
                self.assertEqual(authenticated["terminal_step"], 3)
                (source / "finished-1.msgpack").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Physical source"):
                    design.authenticate_task(task, root / "data", store, "analysis", database)
                (source / "finished-1.msgpack").unlink()
                row["metadata"]["HKParams"]["Influence"] = 0.9
                store.put(design.PRIMARY_NAMESPACE, key, row)
                with self.assertRaisesRegex(ValueError, "parameters differ"):
                    design.authenticate_task(task, root / "data", store, "analysis", database)

    def test_default_physical_layout_and_origin_follow_each_selected_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = root / "primary.sqlite"
            with DocumentStore(database) as store:
                for dataset in ("data1", "data3", "archive-2026"):
                    task = design.coordinates("smoke", dataset=dataset)[0]
                    source = root / "data" / dataset / "run" / task["run_id"]
                    row = certified_source(task, source)
                    store.put(
                        design.PRIMARY_NAMESPACE, fingerprint(["analysis", "original-" + dataset, task["run_id"]]), row
                    )
                    authenticated = design.authenticate_task(task, root / "data", store, "analysis", database)
                    self.assertEqual(authenticated["source"], str(source.resolve()))
                    self.assertEqual(authenticated["primary_reference"]["origin"], "original-" + dataset)
                    self.assertEqual(authenticated["dataset"], dataset)

    def test_custom_root_primary_origin_and_namespace_use_real_authenticated_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = design.coordinates("smoke", dataset="archive-2026")[0]
            run_root = root / "flat-archive"
            source = run_root / task["run_id"]
            row = certified_source(task, source, origin="published-archive", analysis_id="custom-analysis")
            database = root / "custom-certificates" / "custom.sqlite"
            with DocumentStore(database) as store:
                store.put("custom-primary", fingerprint(["custom-analysis", "published-archive", task["run_id"]]), row)
                authenticated = design.authenticate_task(
                    task,
                    root / "unused-data-root",
                    store,
                    "custom-analysis",
                    database,
                    run_root=run_root,
                    source_origin=" published-archive ",
                    primary_namespace=" custom-primary ",
                )
                self.assertEqual(authenticated["source"], str(source.resolve()))
                self.assertEqual(authenticated["primary_reference"]["database"], str(database.resolve()))
                self.assertEqual(authenticated["primary_reference"]["analysis_id"], "custom-analysis")
                self.assertEqual(authenticated["primary_reference"]["origin"], "published-archive")
                self.assertEqual(authenticated["primary_reference"]["namespace"], "custom-primary")
                self.assertEqual(authenticated["pathway"], "SbP")
                key = fingerprint(["custom-analysis", "published-archive", task["run_id"]])
                for field in ("name", "origin", "analysis_id"):
                    changed = dict(row, **{field: "wrong-" + field})
                    store.put("custom-primary", key, changed)
                    with (
                        self.subTest(identity_field=field),
                        self.assertRaisesRegex(ValueError, "identity|key|reference"),
                    ):
                        design.authenticate_task(
                            task,
                            root / "unused-data-root",
                            store,
                            "custom-analysis",
                            database,
                            run_root=run_root,
                            source_origin="published-archive",
                            primary_namespace="custom-primary",
                        )
                store.put("custom-primary", key, row)
                for invalid in ("", " \t "):
                    with self.subTest(origin=invalid), self.assertRaisesRegex(ValueError, "empty|blank|origin"):
                        design.authenticate_task(
                            task,
                            root / "unused",
                            store,
                            "custom-analysis",
                            database,
                            run_root=run_root,
                            source_origin=invalid,
                            primary_namespace="custom-primary",
                        )
                    with self.subTest(namespace=invalid), self.assertRaisesRegex(ValueError, "empty|blank|namespace"):
                        design.authenticate_task(
                            task,
                            root / "unused",
                            store,
                            "custom-analysis",
                            database,
                            run_root=run_root,
                            source_origin="published-archive",
                            primary_namespace=invalid,
                        )

    def test_failed_preparation_freezes_custom_source_configuration_and_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = design.coordinates("smoke", dataset="archive-2026")[0]
            run_root = root / "flat-archive"
            database = root / "custom-primary.sqlite"
            with DocumentStore(database):
                pass
            options = dict(groups={}, bridges=dict(stop_at_contact=False))
            with (
                patch.object(study, "probe_binding", return_value=dict(binary="not-executed")),
                patch.object(study, "native_options", return_value=options),
                patch.object(study, "coordinates", return_value=[task]),
                patch.object(
                    design, "observed_source", side_effect=AssertionError("missing primary must not probe raw input")
                ),
            ):
                manifest = study.prepare(
                    root / "study",
                    data_root=root / "unused-data",
                    primary_database=database,
                    analysis_id="custom-analysis",
                    micro_root=root / "unused-model",
                    profile="smoke",
                    dataset="archive-2026",
                    run_root=run_root,
                    source_origin=" published-archive ",
                    primary_namespace=" custom-primary ",
                )
            selected = manifest["tasks"][0]
            self.assertEqual(selected["id"], task["id"])
            self.assertEqual(selected["dataset"], "archive-2026")
            self.assertEqual(
                resolve_path(selected["source"], base=root / "study"), (run_root / task["run_id"]).resolve()
            )
            self.assertFalse(Path(selected["source"]).is_absolute())
            self.assertEqual(manifest["path_schema"], 2)
            self.assertEqual(selected["preparation_status"], "failed")
            self.assertEqual(selected["source_fingerprint"], "")
            binding = manifest["source_selection"]
            self.assertEqual(binding["dataset"], "archive-2026")
            self.assertEqual(resolve_path(binding["run_root"], base=root / "study"), run_root.resolve())
            self.assertEqual(binding["source_origin"], "published-archive")
            self.assertEqual(binding["primary_namespace"], "custom-primary")
            self.assertEqual(resolve_path(binding["primary_database"], base=root / "study"), database.resolve())
            self.assertEqual(binding["analysis_id"], "custom-analysis")

    def test_prepare_cli_forwards_custom_source_flags_and_preserves_defaults(self):
        from experiments.paper.reposting.natural_evolution import __main__ as cli

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            common = [
                "prepare",
                "--study",
                str(root / "study"),
                "--profile",
                "smoke",
                "--primary-database",
                str(root / "primary.sqlite"),
                "--analysis-id",
                "analysis",
            ]
            result = dict(study_id="mock", tasks=[{}])
            with (
                patch("common.runtime.environment.runtime_environment", return_value={}),
                patch.object(study, "prepare", return_value=result) as prepare,
                patch("sys.stdout", new_callable=io.StringIO),
            ):
                self.assertEqual(cli.main(common + ["--data-root", str(root / "archive-parent")]), 0)
                self.assertEqual(prepare.call_args.kwargs["dataset"], "data2")
                self.assertIsNone(prepare.call_args.kwargs["run_root"])
                self.assertIsNone(prepare.call_args.kwargs["source_origin"])
                self.assertEqual(prepare.call_args.kwargs["primary_namespace"], design.PRIMARY_NAMESPACE)
                self.assertEqual(
                    cli.main(
                        common
                        + [
                            "--dataset",
                            "archive-2026",
                            "--run-root",
                            str(root / "flat"),
                            "--source-origin",
                            "published-archive",
                            "--primary-namespace",
                            "custom-primary",
                            "--primary-database",
                            str(root / "custom.sqlite"),
                            "--analysis-id",
                            "custom-analysis",
                        ]
                    ),
                    0,
                )
                actual = prepare.call_args.kwargs
                self.assertEqual(actual["dataset"], "archive-2026")
                self.assertEqual(actual["run_root"], root / "flat")
                self.assertEqual(actual["source_origin"], "published-archive")
                self.assertEqual(actual["primary_namespace"], "custom-primary")
                self.assertEqual(actual["primary_database"], root / "custom.sqlite")
                self.assertEqual(actual["analysis_id"], "custom-analysis")
                prepare.reset_mock()
                with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as rejected:
                    cli.main(common + ["--data-root", str(root / "archive-parent"), "--run-root", str(root / "flat")])
                self.assertEqual(rejected.exception.code, 2)
                prepare.assert_not_called()

    def test_manifest_tampering_and_output_overlap_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            value = dict(schema=1, tasks=[dict(id="one")])
            value["manifest_sha256"] = fingerprint(value)
            atomic_json(root / "study.json", value)
            self.assertEqual(len(design.load_manifest(root)["tasks"]), 1)
            value["tasks"].append(dict(id="two"))
            atomic_json(root / "study.json", value)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                design.load_manifest(root)
            for output, source in ((root, root), (root / "output", root), (root, root / "source")):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    study._separate(output, source)

    def test_failure_receipt_preserves_selected_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = dict(id="one", source_fingerprint="frozen")
            manifest = dict(study_id="study")
            with patch.object(study, "_compute_native", side_effect=ValueError("changed source")):
                with self.assertRaisesRegex(ValueError, "changed source"):
                    study._compute(task, study=root, manifest=manifest)
            value = json.loads((root / "runs/one/completion.json").read_text())
            self.assertEqual(value["status"], "failed")
            self.assertEqual(value["source_fingerprint"], "frozen")

    def test_resume_limit_advances_past_cached_tasks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tasks = [dict(id=name) for name in ("one", "two", "three")]
            manifest = dict(study_id="study", profile="smoke", tasks=tasks)
            done = set()

            def result(directory, selected, task, **kwargs):
                return dict(status="complete") if task["id"] in done else None

            def compute(task, **kwargs):
                done.add(task["id"])
                return dict(status="complete")

            with (
                patch.object(study, "load_manifest", return_value=manifest),
                patch.object(study, "_check_binding"),
                patch.object(study, "completion", side_effect=result),
                patch.object(study, "_compute", side_effect=compute),
            ):
                study.collect(root, concurrency=1, limit=1)
                self.assertEqual(done, {"one"})
                study.collect(root, concurrency=1, resume=True, limit=1)
                self.assertEqual(done, {"one", "two"})

    def test_native_group_config_and_horizon_are_authenticated(self):
        task = dict(id="one", source_fingerprint="source", terminal_step=20)
        options = dict(groups=dict(bandwidth=0.01), bridges=dict(branch_sides=True))
        protocol = dict(
            native_options=options,
            max_step=10,
            collection=dict(channels=["U"], scopes=["union"], products=["episodes"]),
        )
        manifest = dict(study_id="study", protocol=protocol)
        native = dict(
            user_metadata=dict(study_id="study", task_id="one", source_fingerprint="source"),
            analysis=dict(group_options=options["groups"], bridge_options=options["bridges"]),
            first_step=0,
            last_step=10,
            observations=11,
            sampled=False,
        )
        store = SimpleNamespace(metadata=native, population=500, source_max_step=20, selection=protocol["collection"])
        study.validate_native_collection(store, manifest, task)
        native["analysis"]["group_options"] = dict(bandwidth=0.02)
        with self.assertRaisesRegex(ValueError, "group configuration"):
            study.validate_native_collection(store, manifest, task)
        native["analysis"]["group_options"] = options["groups"]
        native["observations"] = 10
        with self.assertRaisesRegex(ValueError, "horizon"):
            study.validate_native_collection(store, manifest, task)

    def test_owned_output_alias_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "study").mkdir()
            (root / "outside").mkdir()
            try:
                (root / "study/runs").symlink_to(root / "outside", target_is_directory=True)
            except OSError as error:
                self.skipTest(str(error))
            with self.assertRaisesRegex(ValueError, "alias|junction"):
                study._run_directory(root / "study", dict(id="one"))

    def test_only_frozen_unavailable_is_skipped_after_explicit_acknowledgement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = dict(
                id="unavailable",
                source_fingerprint="",
                preparation_status="failed",
                preparation_error="missing certified input",
            )
            manifest = dict(study_id="study", profile="smoke", tasks=[task])
            with (
                patch.object(study, "load_manifest", return_value=manifest),
                patch.object(study, "_check_binding"),
                patch.object(study, "_compute", side_effect=AssertionError("must not start native measurement")),
            ):
                with self.assertRaisesRegex(ValueError, "--skip-unavailable"):
                    study.collect(root)
                result = study.collect(root, skip_unavailable=True)
                self.assertEqual(result["unavailable"], 1)
                stored = study.completion(root, manifest, task)
                self.assertFalse(stored["native_measurement_started"])
                stored["error"] = "different error"
                atomic_json(root / "runs/unavailable/completion.json", stored)
                with self.assertRaisesRegex(ValueError, "does not match"):
                    study.completion(root, manifest, task)


if __name__ == "__main__":
    unittest.main()
