"""Fixed-cell weighting, censor-aware export and portable-figure contracts."""
from __future__ import annotations

import csv
from contextlib import closing, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest import mock

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np

from common.experiments.progress import Progress
from common.io.json import fingerprint, sha
from common.statistics import box_summary
from experiments.paper.reposting.natural_evolution import analysis, figures
from tests.test_bridge_dynamics_library import write_collection


def task(identifier, cell, *, p=.5, policy="OpinionM9"):
    return dict(id=identifier, run_id=identifier, dataset="data2", replicate=0, alpha=.03, q=.01,
                p=p, policy=policy, history=0, parameter_cell=cell, region="influence", pathway="PbS",
                source="/not-read", source_fingerprint="source-" + identifier)


def metric(identity, value, *, metric="mean_count", status="estimated", channel="P"):
    return dict(identity, channel=channel, scope="union", window_kind="epoch_age", horizon=128,
                tau=None, weighting=None, entry_class=None, metric=metric, value=value, status=status)


def write_study(root, identities, *, completed=()):
    root.mkdir(parents=True)
    manifest = dict(schema=1, study_id="test-study", profile="smoke", tasks=identities,
                    protocol=dict(horizons=[128], taus=[16], max_step=512,
                                  channels=["U", "O", "P"], analysis_scopes=["union"]))
    manifest["manifest_sha256"] = fingerprint(manifest)
    (root / "study.json").write_text(json.dumps(manifest), encoding="utf-8")
    for selected in identities:
        if selected["id"] not in completed:
            continue
        directory = root / "runs" / selected["id"]
        write_collection(directory)
        # Keep the independent hand-worked data while making the three signal
        # channels identical. In particular, unknown exposure is never zeroed.
        connection = sqlite3.connect(directory / "results.sqlite")
        for name in ("summaries", "step_stats", "episodes"):
            fields = [row[1] for row in connection.execute(f'PRAGMA table_info("{name}")') if row[1] != "id"]
            for channel in (1, 2):
                columns = ",".join('"' + field + '"' for field in fields)
                expressions = ",".join(str(channel) if field == "channel" else '"' + field + '"' for field in fields)
                connection.execute(f'INSERT INTO "{name}"({columns}) SELECT {expressions} FROM "{name}" WHERE channel=0')
        connection.commit()
        connection.close()
        metadata_path = directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["resolved_selection"]["channels"] = ["U", "O", "P"]
        metadata["user_metadata"] = dict(study_id=manifest["study_id"], task_id=selected["id"],
                                         source_fingerprint=selected["source_fingerprint"])
        database = directory / "results.sqlite"
        metadata["files"]["results.sqlite"] = dict(bytes=database.stat().st_size, sha256=sha(database))
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        completion = dict(schema=1, status="complete", task_id=selected["id"], study_id=manifest["study_id"],
                          source_fingerprint=selected["source_fingerprint"], metadata_sha256=sha(metadata_path),
                          scientific_params={key: selected[key] for key in ("alpha", "q", "p", "policy", "history")})
        (directory / "completion.json").write_text(json.dumps(completion), encoding="utf-8")
    return root


class BoxMixtureTests(unittest.TestCase):
    def test_equal_cell_mean_does_not_weight_the_more_populated_cell_twice(self):
        identities = [task("a0", "A"), task("a1", "A"), task("b0", "B")]
        rows = [metric(identity, value) for identity, value in zip(identities, (0, 2, 100))]
        summaries = analysis.summarize_boxes(rows, identities)
        mixed = next(row for row in summaries if row["level"] == "equal_cell" and row["pathway"] == "all")
        self.assertEqual(mixed["mean"], 50.5)
        self.assertEqual(mixed["median"], 2)
        self.assertEqual((mixed["cells_supported"], mixed["selected_n"]), (2, 3))

    def test_missing_cell_is_not_silently_removed_from_fixed_mixture(self):
        identities = [task("a", "A"), task("b", "B")]
        rows = [metric(identities[0], 12), metric(identities[1], None, status="insufficient_followup")]
        summaries = analysis.summarize_boxes(rows, identities)
        mixed = next(row for row in summaries if row["level"] == "equal_cell" and row["pathway"] == "all")
        self.assertIsNone(mixed["mean"])
        self.assertEqual(mixed["status"], "missing_cell_support")
        self.assertEqual(json.loads(mixed["missing_cells"]), ["B"])
        self.assertEqual((mixed["valid_n"], mixed["na_n"]), (1, 1))

    def test_unweighted_quartiles_and_invalid_inputs(self):
        result = box_summary([0, 2, 4, 8])
        self.assertEqual((result["q1"], result["median"], result["q3"]), (1.5, 3., 5.))
        self.assertIsNone(box_summary([])["median"])
        for values, weights in (([float("nan")], None), ([1], [-1]), ([1], [1, 2])):
            with self.subTest(values=values, weights=weights), self.assertRaises(ValueError):
                box_summary(values, weights)


class AnalysisExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        # These hand-worked SQLite products exercise statistical selection, not
        # native discovery certificates. The study integration suite owns that
        # validator; keep its identity precondition visible in this fixture.
        def validate_fixture(store, manifest, selected, *, study):
            expected = dict(study_id=manifest["study_id"], task_id=selected["id"],
                            source_fingerprint=selected["source_fingerprint"])
            self.assertEqual(store.metadata["user_metadata"], expected)
        patcher = mock.patch("experiments.paper.reposting.natural_evolution.study.validate_native_collection",
                             side_effect=validate_fixture)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_progress_phases_keep_na_work_distinct_and_stdout_json_only(self):
        from experiments.paper.reposting.natural_evolution.__main__ import main

        identities = [task("one", "A"), task("missing", "B")]
        study = write_study(self.root / "study", identities, completed=("one",))
        output = self.root / "analysis"
        meters = []
        progress = analysis.Progress
        def observe(*args, **kwargs):
            self.assertEqual((kwargs["interval"], kwargs["min_interval"]), (10, 1))
            meter = progress(*args, **kwargs)
            meters.append(meter)
            return meter
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(analysis, "Progress", side_effect=observe), redirect_stdout(stdout), redirect_stderr(stderr):
            result = main(["analyze", "--study", str(study), "--output", str(output), "--preliminary"])
        self.assertEqual(result, 0)
        receipt = json.loads(stdout.getvalue())
        self.assertEqual(receipt["collection_states"], {"complete": 1, "missing": 1})
        self.assertEqual([meter.label for meter in meters], ["bridge analyze/" + name for name in
                         ("authenticate", "statistics", "aggregate", "export", "hash")])
        for meter in meters:
            self.assertEqual(dict(meter.states), {"complete": meter.total})
            self.assertEqual(meter.snapshot()["done"], meter.total)
            self.assertIn(meter.label, stderr.getvalue())
            self.assertIsNone(meter.thread)
        statistics = meters[1]
        self.assertEqual(statistics.groups, {"one": ("measured", .5, "OpinionM9"),
                                             "missing": ("unavailable", "missing")})
        self.assertEqual(set(meters[2].groups.values()), {"index", "group"})
        self.assertEqual(meters[3].order, list(analysis.TABLES))
        self.assertEqual(set(meters[4].order), {"analysis_manifest.json", "analysis.sqlite",
                                               *(name + ".csv" for name in analysis.TABLES)})
        self.assertNotIn("CACHE", stderr.getvalue())
        # Existing native completions are inputs, not a cache of these derived
        # statistics. Repeating an analysis still performs both measured and NA
        # work and must not train the reporter with fictitious cache hits.
        with mock.patch.object(analysis, "Progress", side_effect=observe), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            analysis.analyze(study, output, preliminary=True)
        self.assertEqual(dict(meters[6].states), {"complete": 2})

    def test_progress_reports_authentication_failure_before_statistics(self):
        selected = task("one", "A")
        study = write_study(self.root / "study", [selected], completed=("one",))
        path = study / "runs/one/completion.json"
        document = json.loads(path.read_text())
        document["source_fingerprint"] = "changed"
        path.write_text(json.dumps(document))
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaisesRegex(ValueError, "source differs"):
            analysis.analyze(study, self.root / "analysis")
        self.assertIn("bridge analyze/authenticate", stderr.getvalue())
        self.assertIn("FAIL one", stderr.getvalue())
        self.assertNotIn("bridge analyze/statistics", stderr.getvalue())
        self.assertFalse((self.root / "analysis").exists())

    def test_progress_heartbeats_during_a_single_long_statistical_task(self):
        study = write_study(self.root / "study", [task("one", "A")], completed=("one",))
        measure = analysis._measure_task
        main_thread = threading.get_ident()
        heartbeats = []
        class HeartbeatProgress(Progress):
            def __init__(self, *args, **kwargs):
                kwargs["interval"] = .01
                super().__init__(*args, **kwargs)
            def emit(self):
                if threading.get_ident() != main_thread:
                    heartbeats.append(self.label)
                super().emit()
        def slow_measure(*args, **kwargs):
            time.sleep(.07)
            return measure(*args, **kwargs)
        with mock.patch.object(analysis, "Progress", HeartbeatProgress), \
                mock.patch.object(analysis, "_measure_task", side_effect=slow_measure), redirect_stderr(io.StringIO()):
            analysis.analyze(study, self.root / "analysis")
        self.assertIn("bridge analyze/statistics", heartbeats)

    def test_missing_selected_runs_require_preliminary_and_remain_na(self):
        identities = [task("one", "A"), task("two", "B")]
        study = write_study(self.root / "study", identities, completed=("one",))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            analysis.analyze(study, self.root / "rejected")
        receipt = analysis.analyze(study, self.root / "preliminary", preliminary=True)
        rows, _ = analysis.read_export(self.root / "preliminary", "run_metrics")
        missing = [row for row in rows if row["id"] == "two"]
        self.assertTrue(missing)
        self.assertTrue(all(row["value"] is None and row["status"] == "missing" for row in missing))
        self.assertEqual(receipt["collection_states"], {"complete": 1, "missing": 1})

    def test_only_frozen_matching_unavailable_sources_can_be_explicitly_accepted(self):
        good = task("one", "A")
        missing = dict(task("two", "B"), source_fingerprint="", preparation_status="failed",
                       preparation_error="frozen primary reference is missing")
        study = write_study(self.root / "study", [good, missing], completed=("one",))
        directory = study / "runs/two"
        directory.mkdir()
        unavailable = dict(schema=1, status="unavailable", task_id="two", study_id="test-study",
                           source_fingerprint="", error=missing["preparation_error"])
        completion = directory / "completion.json"
        completion.write_text(json.dumps(unavailable))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            analysis.analyze(study, self.root / "requires-explicit-acceptance")
        output = self.root / "allowed"
        receipt = analysis.analyze(study, output, allow_unavailable=True)
        self.assertEqual((receipt["selected_runs"], receipt["measured_runs"], receipt["unavailable_runs"]), (2, 1, 1))
        self.assertTrue(receipt["partial_source_coverage"])
        self.assertFalse(receipt["preliminary"])
        self.assertEqual((receipt["study_profile"], receipt["source_cap"]), ("smoke", 512))
        rows, _ = analysis.read_export(output, "run_metrics")
        self.assertTrue(all(row["value"] is None for row in rows if row["id"] == "two"))
        binding = json.loads((output / "analysis_manifest.json").read_text())
        self.assertTrue(binding["allow_unavailable"])
        # Neither a changed reason nor an unavailable marker on an authenticated
        # task may be hidden by either coverage flag.
        for change in (dict(error="a runtime failure"), dict(source_fingerprint="not-frozen")):
            completion.write_text(json.dumps(dict(unavailable, **change)))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "frozen|source differs"):
                analysis.analyze(study, self.root / "bad-evidence", allow_unavailable=True, preliminary=True)
        completion.write_text(json.dumps(unavailable))
        first = study / "runs/one/completion.json"
        original = json.loads(first.read_text())
        first.write_text(json.dumps(dict(original, status="unavailable", error="unexpected")))
        with self.assertRaisesRegex(ValueError, "frozen preparation"):
            analysis.analyze(study, self.root / "not-predeclared", allow_unavailable=True, preliminary=True)

    def test_allow_unavailable_does_not_accept_other_missing_or_runtime_failures(self):
        identity = task("one", "A")
        study = write_study(self.root / "study", [identity])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            analysis.analyze(study, self.root / "missing", allow_unavailable=True)
        directory = study / "runs/one"
        directory.mkdir(parents=True)
        failed = dict(schema=1, status="failed", study_id="test-study", task_id="one",
                      source_fingerprint=identity["source_fingerprint"], error="transient native failure")
        (directory / "completion.json").write_text(json.dumps(failed))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            analysis.analyze(study, self.root / "failed", allow_unavailable=True)

    def test_unknown_count_and_short_censored_survival_are_not_zero(self):
        study = write_study(self.root / "study", [task("one", "A", p=0)], completed=("one",))
        output = self.root / "analysis"
        analysis.analyze(study, output)
        rows, _ = analysis.read_export(output, "run_metrics")
        chosen = [row for row in rows if row["channel"] == "P" and row["window_kind"] == "epoch_age"]
        count = next(row for row in chosen if row["metric"] == "mean_count")
        self.assertIsNone(count["value"])
        self.assertEqual(count["status"], "unknown_exposure")
        loss = next(row for row in chosen if row["metric"] == "loss_intensity")
        self.assertAlmostEqual(loss["value"], 2000/7)
        life = next(row for row in chosen if row["metric"] == "rmst" and row["entry_class"] == "onset_known"
                    and row["weighting"] == "holder")
        self.assertIsNone(life["value"])
        self.assertEqual(life["status"], "insufficient_followup")
        self.assertGreater(life["upper"], life["lower"])
        contrasts, _ = analysis.read_export(output, "opinion_post")
        self.assertTrue(all(row["p0_identity_check"] in ("equal", "not_comparable") for row in contrasts))

    def test_analysis_uses_row_tables_and_filtered_streaming_export(self):
        study = write_study(self.root / "study", [task("one", "A")], completed=("one",))
        output = self.root / "analysis"
        receipt = analysis.analyze(study, output)
        self.assertEqual(receipt["schema"], 2)
        with closing(sqlite3.connect(output / "analysis.sqlite")) as connection:
            self.assertIsNone(connection.execute("SELECT name FROM sqlite_master WHERE name='documents'").fetchone())
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM run_metrics").fetchone()[0], receipt["table_rows"]["run_metrics"])
            self.assertGreater(receipt["table_rows"]["survival_curves"], 1)
            self.assertIn("_row_id", [column[1] for column in connection.execute("PRAGMA table_info(survival_curves)")])
        selected, _ = analysis.read_export(output, "run_metrics", stream=True,
            filters=dict(scope="union", channel="P", metric="loss_intensity", horizon=128, window_kind="epoch_age"))
        self.assertNotIsInstance(selected, list)
        self.assertAlmostEqual(next(selected)["value"], 2000/7)
        self.assertEqual(list(selected), [])
        with mock.patch("csv.DictReader", side_effect=AssertionError("plot must query SQL, not expand CSV")):
            boxes, points, _ = figures._plot_data(output, self.root / "figures", horizon=128, tau=16, window_kind="epoch_age")
        self.assertTrue(boxes)
        self.assertTrue(all(row["scope"] == "union" and row["horizon"] == 128 for row in points))
        self.assertLess(len(points), receipt["table_rows"]["run_metrics"])

    def test_unavailable_expected_grid_retains_every_requested_scope(self):
        identity = dict(task("one", "A"), source_fingerprint="", preparation_status="failed", preparation_error="frozen missing")
        study = write_study(self.root / "study", [identity])
        manifest_path = study / "study.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["protocol"]["analysis_scopes"] = ["union", "pair", "side0", "side1"]
        manifest.pop("manifest_sha256")
        manifest["manifest_sha256"] = fingerprint(manifest)
        manifest_path.write_text(json.dumps(manifest))
        directory = study / "runs/one"
        directory.mkdir(parents=True)
        (directory / "completion.json").write_text(json.dumps(dict(schema=1, status="unavailable", study_id="test-study",
            task_id="one", source_fingerprint="", error="frozen missing")))
        output = self.root / "analysis"
        analysis.analyze(study, output, allow_unavailable=True)
        rows, _ = analysis.read_export(output, "run_metrics")
        self.assertEqual({row["scope"] for row in rows}, {"union", "pair", "side0", "side1"})
        self.assertTrue(all(row["value"] is None for row in rows))
        self.assertTrue(all(row["status"] == "unavailable_channel_side" for row in rows
                            if row["channel"] == "U" and row["scope"] in ("side0", "side1")))
        self.assertTrue(all(row["status"] == "unavailable" for row in rows if row["channel"] == "P"))

    def test_changed_completion_and_tampered_portable_tables_are_rejected(self):
        identity = task("one", "A")
        study = write_study(self.root / "study", [identity], completed=("one",))
        completion_path = study / "runs/one/completion.json"
        completion = json.loads(completion_path.read_text())
        completion["source_fingerprint"] = "wrong"
        completion_path.write_text(json.dumps(completion))
        with self.assertRaisesRegex(ValueError, "source differs"):
            analysis.analyze(study, self.root / "rejected")
        completion["source_fingerprint"] = identity["source_fingerprint"]
        completion_path.write_text(json.dumps(completion))
        output = self.root / "analysis"
        analysis.analyze(study, output)
        path = output / "run_metrics.csv"
        path.write_text(path.read_text() + "tampered")
        with self.assertRaisesRegex(ValueError, "frozen receipt"):
            analysis.read_export(output, "run_metrics")

    def test_changed_offline_estimator_requires_a_new_analysis_directory(self):
        study = write_study(self.root / "study", [task("one", "A")], completed=("one",))
        output = self.root / "analysis"
        analysis.analyze(study, output)
        changed = dict(analysis._analysis_sources(), **{"src/common/statistics.py": "changed"})
        with mock.patch.object(analysis, "_analysis_sources", return_value=changed):
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                analysis.analyze(study, output)
            # The collection remains usable by a new analysis, rather than
            # requiring unnecessary native remeasurement after an estimator fix.
            receipt = analysis.analyze(study, self.root / "new-analysis")
            self.assertEqual(receipt["status"], "passed")

    def test_analysis_rejects_source_database_and_owned_output_overlap(self):
        source = self.root / "raw-source"
        source.mkdir()
        marker = source / "keep.bin"
        marker.write_bytes(b"unchanged original")
        primary = self.root / "primary" / "statistics.sqlite"
        primary.parent.mkdir()
        primary.write_bytes(b"primary identity")
        identity = dict(task("one", "A"), source=str(source), primary_reference={"database": str(primary)})
        study = write_study(self.root / "study", [identity], completed=("one",))
        outputs = [source, source / "analysis", primary.parent, self.root]
        outputs.extend(study / name / "analysis" for name in ("runs", "discovery", "runtime", "control", "retired_attempts"))
        for output in outputs:
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "overlaps|contain"):
                analysis.analyze(study, output)
        self.assertEqual(marker.read_bytes(), b"unchanged original")
        self.assertEqual(primary.read_bytes(), b"primary identity")
        # A disjoint sibling inside the study remains the normal supported API.
        receipt = analysis.analyze(study, study / "analysis")
        self.assertEqual(receipt["status"], "passed")

    def test_analysis_rejects_source_alias_before_writing(self):
        source = self.root / "raw-source"
        source.mkdir()
        alias = self.root / "raw-alias"
        try:
            alias.symlink_to(source, target_is_directory=True)
        except OSError as error:
            self.skipTest(str(error))
        identity = dict(task("one", "A"), source=str(source))
        study = write_study(self.root / "study", [identity], completed=("one",))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            analysis.analyze(study, alias / "analysis")
        self.assertEqual(list(source.iterdir()), [])

    def test_failed_sources_still_protect_the_frozen_database_and_run_root(self):
        run_root = self.root / "custom-runs"
        run_root.mkdir()
        primary = self.root / "primary" / "statistics.sqlite"
        primary.parent.mkdir()
        primary.write_bytes(b"keep original database")
        identity = dict(task("missing", "A"), source=str(run_root / "missing"),
                        source_fingerprint="", preparation_status="failed", preparation_error="missing reference",
                        primary_reference={})
        study = write_study(self.root / "study", [identity])
        path = study / "study.json"
        manifest = json.loads(path.read_text())
        manifest["source_selection"] = dict(run_root=str(run_root), primary_database=str(primary))
        manifest["manifest_sha256"] = fingerprint({key: value for key, value in manifest.items()
                                                   if key != "manifest_sha256"})
        path.write_text(json.dumps(manifest))
        for output in (run_root / "analysis", primary.parent):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "overlaps"):
                analysis.analyze(study, output, preliminary=True)
        output = study / "analysis"
        analysis.analyze(study, output, preliminary=True)
        with analysis.AnalysisTables(output) as tables:
            protected = {row["path"] for row in tables.binding["protected_inputs"]}
            self.assertIn(str(primary.resolve()), protected)
            self.assertIn(str(run_root.resolve()), protected)
        self.assertEqual(primary.read_bytes(), b"keep original database")

    def test_renderer_protects_portable_inputs_and_rejects_binding_tampering(self):
        source = self.root / "raw-source"
        source.mkdir()
        identity = dict(task("one", "A"), source=str(source))
        study = write_study(self.root / "study", [identity], completed=("one",))
        output = study / "analysis"
        analysis.analyze(study, output)
        for destination in (output, output / "figures", output.parent, source / "figures", study / "runtime" / "figures"):
            with self.subTest(destination=destination), self.assertRaisesRegex(ValueError, "overlaps"):
                figures.render(output, destination)
        binding = output / "analysis_manifest.json"
        document = json.loads(binding.read_text())
        document["protected_inputs"] = []
        binding.write_text(json.dumps(document))
        with self.assertRaisesRegex(ValueError, "analysis binding"):
            analysis.read_export(output, "run_metrics")
        with self.assertRaisesRegex(ValueError, "analysis binding"):
            figures.render(output, self.root / "otherwise-safe-figures")
        self.assertFalse((self.root / "otherwise-safe-figures").exists())

    def test_renderer_handles_true_zero_and_missing_censor_bounds(self):
        identity = task("one", "A", p=0)
        point = metric(identity, 0)
        box = analysis.summarize_boxes([point], [identity])
        fig, ax = plt.subplots()
        self.addCleanup(lambda: plt.close(fig))
        with mock.patch("ehk.bridges.Reader", side_effect=AssertionError("renderer must remain offline")):
            figures._draw(ax, "d", "OpinionM9", box, [point], tau=16)
        self.assertEqual(ax.get_yscale(), "symlog")
        self.assertTrue(any(np.asarray(collection.get_offsets()).shape[0] for collection in ax.collections))
        counts = ax.texts[0].get_text()
        figures._decorate(np.asarray([[ax]]), ["(d1)"])
        self.assertEqual(ax.texts[0].get_text(), counts)
        self.assertEqual(ax.texts[-1].get_text(), "(d1)")
        self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()], ["0"])

    def test_smoke_and_source_unavailability_are_visible_without_legend_overlap(self):
        receipt = dict(study_profile="smoke", source_cap=512, selected_runs=24, measured_runs=23,
                       unavailable_runs=1, unresolved_runs=0, partial_source_coverage=True, preliminary=False)
        banner, caption = figures._coverage_labels(receipt)
        self.assertIn("SMOKE", banner)
        self.assertIn("SOURCE UNAVAILABLE: 1/24", banner)
        self.assertIn("Measured 23/24", caption)
        fig, axes = plt.subplots(2, 3, figsize=(17, 10), layout="constrained")
        self.addCleanup(lambda: plt.close(fig))
        figures._legend(fig, turnover=True)
        title = figures._banner(fig, banner)
        fig.canvas.draw()
        assert isinstance(fig.canvas, FigureCanvasAgg)
        renderer = fig.canvas.get_renderer()
        self.assertFalse(title.get_window_extent(renderer).overlaps(fig.legends[0].get_window_extent(renderer)))


if __name__ == "__main__":
    unittest.main()
