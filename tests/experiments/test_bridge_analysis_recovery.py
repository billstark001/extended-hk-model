"""Recover only complete, compatible raw statistics; never repeat estimation."""

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from common.io.json import sha
from common.io.references import resolve_path
from common.storage.tables import RowTables
from experiments.paper.reposting.natural_evolution import analysis
from experiments.paper.reposting.natural_evolution.__main__ import main
from tests.experiments.test_bridge_dynamics_analysis import task, write_study


class AnalysisRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        validator = mock.patch("experiments.paper.reposting.natural_evolution.study.validate_native_collection")
        validator.start()
        self.addCleanup(validator.stop)
        self.stderr = redirect_stderr(io.StringIO())
        self.stderr.__enter__()
        self.addCleanup(self.stderr.__exit__, None, None, None)

    def failed_source(self, *, missing=False):
        identities = [task("one", "A")]
        if missing:
            identities.append(task("two", "B"))
        study = write_study(self.root / "study", identities, completed=("one",))
        source = self.root / "failed"
        with mock.patch.object(analysis, "summarize_boxes", side_effect=RuntimeError("aggregate failed")):
            with self.assertRaisesRegex(RuntimeError, "aggregate failed"):
                analysis.analyze(study, source, preliminary=missing)
        self.assertFalse((source / "analysis_receipt.json").exists())
        return study, source

    def recover(self, study, source, output, **kwargs):
        with (
            mock.patch("ehk.bridges.Reader", side_effect=AssertionError("must not read native episodes")),
            mock.patch.object(analysis, "_measure_task", side_effect=AssertionError("must not recompute statistics")),
        ):
            return analysis.analyze(study, output, reuse_statistics=source, **kwargs)

    def edit_binding(self, source, change):
        path = source / "analysis_manifest.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        change(value)
        path.write_text(json.dumps(value), encoding="utf-8")

    def test_aggregate_failure_recovers_to_new_output_with_exact_scientific_tables(self):
        study, source = self.failed_source()
        original_db, original_manifest = sha(source / "analysis.sqlite"), sha(source / "analysis_manifest.json")
        reference = self.root / "normal"
        analysis.analyze(study, reference)
        output = self.root / "recovered"
        receipt = self.recover(study, source, output)
        self.assertEqual(sha(source / "analysis.sqlite"), original_db)
        self.assertEqual(sha(source / "analysis_manifest.json"), original_manifest)
        self.assertFalse((source / "analysis_receipt.json").exists())
        for name in analysis.TABLES:
            self.assertEqual(sha(reference / (name + ".csv")), sha(output / (name + ".csv")))
        self.assertTrue(receipt["statistics_reused"])
        provenance = receipt["reused_statistics"]
        self.assertEqual(provenance["source_receipt"], "absent_unpublished_local")
        self.assertEqual(provenance["sqlite_sha256"], original_db)
        binding = json.loads((output / "analysis_manifest.json").read_text())
        self.assertEqual(binding["raw_statistics_version"], 1)
        self.assertIn(source.resolve(), {resolve_path(row["path"], base=output) for row in binding["protected_inputs"]})
        self.assertTrue(all(not Path(row["path"]).is_absolute() for row in binding["protected_inputs"]))
        rows, _ = analysis.read_export(output, "run_metrics")
        self.assertTrue(rows)

    def test_legacy_source_requires_the_published_producer_and_unchanged_numerical_dependencies(self):
        study, source = self.failed_source()
        producer_key = "experiments/paper/reposting/natural_evolution/analysis.py"

        def legacy(value):
            value.pop("raw_statistics_version")
            value["source_sha256"][producer_key] = next(iter(analysis.LEGACY_RAW_PRODUCERS))

        self.edit_binding(source, legacy)
        receipt = self.recover(study, source, self.root / "allowed")
        self.assertTrue(receipt["reused_statistics"]["legacy_producer"])
        self.edit_binding(source, lambda value: value["source_sha256"].update({producer_key: "unknown"}))
        with self.assertRaisesRegex(ValueError, "legacy raw producer"):
            self.recover(study, source, self.root / "unknown")

    def test_changed_dependency_and_unknown_contract_refuse_before_output_creation(self):
        study, source = self.failed_source()
        self.edit_binding(
            source, lambda value: value["source_sha256"].update({analysis.RAW_DEPENDENCIES[0]: "changed"})
        )
        output = self.root / "changed"
        with self.assertRaisesRegex(ValueError, "numerical generator dependencies"):
            self.recover(study, source, output)
        self.assertFalse(output.exists())
        self.edit_binding(source, lambda value: value.update(raw_statistics_version=999))
        with self.assertRaisesRegex(ValueError, "incompatible raw-statistics contract"):
            self.recover(study, source, self.root / "version")

    def test_published_figure4_source_keys_remain_readable_without_relabelling(self):
        study, source = self.failed_source()

        def published(value):
            value.pop("raw_statistics_version")
            sources = value["source_sha256"]
            sources.pop("experiments/paper/reposting/natural_evolution/analysis.py")
            sources["experiments/paper/bridge_dynamics/analysis.py"] = next(iter(analysis.LEGACY_RAW_PRODUCERS))
            sources.pop("experiments/paper/reposting/natural_evolution/study.py")
            sources[analysis.PUBLISHED_COLLECTION_SOURCE] = analysis.PUBLISHED_COLLECTION_SHA256

        self.edit_binding(source, published)
        before = sha(source / "analysis_manifest.json")
        receipt = self.recover(study, source, self.root / "published-recovered")
        self.assertEqual(sha(source / "analysis_manifest.json"), before)
        provenance = receipt["reused_statistics"]
        self.assertTrue(provenance["legacy_producer"])
        self.assertEqual(provenance["published_collection_source"]["sha256"], analysis.PUBLISHED_COLLECTION_SHA256)

    def test_missing_duplicate_extra_and_wrong_identity_rows_are_rejected(self):
        for mutation in ("missing", "duplicate", "unknown", "identity"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                root = self.root
                self.root = Path(temporary)
                try:
                    study, source = self.failed_source()
                    with closing(sqlite3.connect(source / "analysis.sqlite")) as connection:
                        if mutation == "missing":
                            connection.execute("DELETE FROM run_metrics WHERE _row_id=1")
                        elif mutation == "duplicate":
                            columns = [
                                row[1]
                                for row in connection.execute("PRAGMA table_info(run_metrics)")
                                if row[1] != "_row_id"
                            ]
                            fields = ",".join('"' + field + '"' for field in columns)
                            connection.execute(
                                "INSERT INTO run_metrics ("
                                + fields
                                + ") SELECT "
                                + fields
                                + " FROM run_metrics LIMIT 1"
                            )
                        elif mutation == "unknown":
                            connection.execute("UPDATE run_metrics SET id='not-selected' WHERE _row_id=1")
                        else:
                            connection.execute("UPDATE run_metrics SET pathway='wrong' WHERE _row_id=1")
                        connection.commit()
                    with self.assertRaisesRegex(
                        ValueError, "incomplete grid|duplicate grid|unknown task|identity differs"
                    ):
                        self.recover(study, source, self.root / "rejected")
                finally:
                    self.root = root

    def test_missing_records_remain_na_and_cannot_be_changed_to_zero(self):
        study, source = self.failed_source(missing=True)
        receipt = self.recover(study, source, self.root / "allowed", preliminary=True)
        self.assertEqual(receipt["collection_states"], {"complete": 1, "missing": 1})
        with closing(sqlite3.connect(source / "analysis.sqlite")) as connection:
            connection.execute("UPDATE run_metrics SET value=0 WHERE id='two'")
            connection.commit()
        with self.assertRaisesRegex(ValueError, "must remain NA"):
            self.recover(study, source, self.root / "zero", preliminary=True)

    def test_fresh_snapshot_protocol_and_auxiliary_task_mismatches_are_rejected(self):
        study, source = self.failed_source()
        self.edit_binding(source, lambda value: value.update(horizons=[64]))
        with self.assertRaisesRegex(ValueError, "freshly authenticated"):
            self.recover(study, source, self.root / "window")
        self.edit_binding(source, lambda value: value.update(horizons=[128]))
        with closing(sqlite3.connect(source / "analysis.sqlite")) as connection:
            connection.execute("UPDATE survival_curves SET id='unknown' WHERE _row_id=1")
            connection.commit()
        with self.assertRaisesRegex(ValueError, "auxiliary table contains an unknown task"):
            self.recover(study, source, self.root / "auxiliary")
        completion = study / "runs/one/completion.json"
        value = json.loads(completion.read_text())
        value["seconds"] = 123
        completion.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "freshly authenticated"):
            self.recover(study, source, self.root / "snapshot")

    def test_published_source_authenticates_receipt_and_refuses_tampered_database(self):
        study = write_study(self.root / "study", [task("one", "A")], completed=("one",))
        source = self.root / "published"
        analysis.analyze(study, source)
        receipt = self.recover(study, source, self.root / "allowed")
        self.assertEqual(receipt["reused_statistics"]["source_receipt"], "passed_receipt_authenticated")
        with closing(sqlite3.connect(source / "analysis.sqlite")) as connection:
            connection.execute("UPDATE run_metrics SET value=123 WHERE _row_id=1")
            connection.commit()
        with self.assertRaisesRegex(ValueError, "published receipt"):
            self.recover(study, source, self.root / "tampered")

    def test_source_changed_during_backup_prevents_publication(self):
        study, source = self.failed_source()
        backup = RowTables.backup

        def changed(store, destination):
            backup(store, destination)
            path = source / "analysis_manifest.json"
            path.write_bytes(path.read_bytes() + b"\n")

        output = self.root / "rejected"
        with mock.patch.object(RowTables, "backup", changed), self.assertRaisesRegex(ValueError, "changed during"):
            self.recover(study, source, output)
        self.assertFalse((output / "analysis_receipt.json").exists())

    def test_no_domain_and_unsupported_side_grid_are_valid_na_without_recomputation(self):
        selected = task("one", "A")
        scopes, channels = ("union", "pair", "side0", "side1"), ("U", "O", "P", "S")
        rows = analysis._empty_rows(selected, "no_core_pair", channels, (64, 128, 256), (8, 16, 32), scopes=scopes)
        groups = analysis._validate_metric_run(
            iter(rows), selected, "complete", channels, (64, 128, 256), (8, 16, 32), scopes
        )
        self.assertEqual(len(rows), 1920)
        self.assertEqual(len(groups), 1920)

    def test_output_source_overlap_existing_output_and_live_journal_are_rejected(self):
        study, source = self.failed_source()
        for output in (source, source / "child", source.parent):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "overlaps"):
                self.recover(study, source, output)
        existing = self.root / "existing"
        existing.mkdir()
        with self.assertRaisesRegex(ValueError, "new output"):
            self.recover(study, source, existing)
        (source / "analysis.sqlite-wal").write_bytes(b"live")
        with self.assertRaisesRegex(ValueError, "quiescent"):
            self.recover(study, source, self.root / "live")

    def test_cli_forwards_the_explicit_reuse_directory(self):
        receipt = dict(status="passed", statistics_reused=True)
        with (
            mock.patch.object(analysis, "analyze", return_value=receipt) as call,
            redirect_stdout(io.StringIO()) as stdout,
        ):
            self.assertEqual(main(["analyze", "--study", "study", "--output", "new", "--reuse-statistics", "old"]), 0)
        call.assert_called_once_with(
            Path("study"), Path("new"), preliminary=False, allow_unavailable=False, reuse_statistics=Path("old")
        )
        self.assertEqual(json.loads(stdout.getvalue()), receipt)


if __name__ == "__main__":
    unittest.main()
