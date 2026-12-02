"""Explicit certificate and CLI contracts for the independent legacy workflow."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from common.io.json import atomic_json, sha
from common.io.tables import write_csv
from experiments.paper.reposting.natural_evolution.fixed_subset.__main__ import main
from experiments.paper.reposting.natural_evolution.fixed_subset.controlled import controlled_tables
from experiments.paper.reposting.natural_evolution.fixed_subset.episodes import episode_tables
from experiments.paper.reposting.natural_evolution.fixed_subset.plots import certified_pathways
from tests.experiments import test_fixed_subset_episodes as episode_fixture
from tests.experiments.fixed_subset_fixtures import complete_profile, write_store_fixture


class ExplicitFrozenEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.scan = self.root / "scan"
        self.scan.mkdir()
        self.plan = self.root / "sample_plan.json"
        self.labels = self.root / "pathway_groups.csv"
        self.receipt = self.root / "pathway_groups_receipt.json"
        base = dict(
            dataset="data2",
            alpha=0.1,
            q=0.01,
            policy="OpinionM9",
            replicate=1,
            history=0,
            source_fingerprint_at_selection=[dict(name="snapshot", bytes=1, mtime_ns=2)],
        )
        self.records = [dict(base, run_id="a", p=0.0), dict(base, run_id="b", p=0.5)]
        evidence = dict(selected_file_stat_matches=1, completed_step=2)
        atomic_json(self.plan, dict(records=self.records))
        write_csv(
            self.labels,
            [
                dict(
                    dataset="data2",
                    run_id=row["run_id"],
                    identity_match=True,
                    metric_revision=6,
                    I_w=0.3,
                    pathway_group="PbS",
                    join_evidence=json.dumps(evidence),
                )
                for row in self.records
            ],
        )
        atomic_json(
            self.receipt,
            dict(
                sample_plan_sha256=sha(self.plan),
                pathway_groups_sha256=sha(self.labels),
                records=[
                    dict(dataset="data2", run_id=row["run_id"], identity_match=True, evidence=evidence)
                    for row in self.records
                ],
            ),
        )
        atomic_json(self.scan / "scan_manifest.json", dict(selected=self.records))
        for row in self.records:
            write_store_fixture(
                self.scan / "runs" / ("data2__" + row["run_id"]),
                {"U": complete_profile()},
                products=("summaries", "series", "episodes"),
                episodes={"U": episode_fixture.EpisodeCollectionTests.episodes("U")},
            )
        self.paths = dict(plan_path=self.plan, labels_path=self.labels, label_receipt_path=self.receipt)

    def test_explicit_frozen_certificate_reaches_all_analysis_adapters(self):
        joined, _ = certified_pathways(self.records, **self.paths)
        self.assertEqual({row["pathway"] for row in joined.values()}, {"PbS"})
        tables, _ = controlled_tables(self.scan, channels=("U",), caps=(1,), **self.paths)
        self.assertEqual(len(tables["controlled_windows"]), 4)
        tables, _ = episode_tables(self.scan, channels=("U",), **self.paths)
        self.assertEqual(len(tables["episode_metrics"]), 2)

    def test_missing_certificate_has_no_repository_fallback(self):
        with self.assertRaisesRegex(ValueError, "requires explicit plan, labels and label receipt"):
            certified_pathways(self.records)
        with self.assertRaisesRegex(ValueError, "choose either"):
            certified_pathways(self.records, **self.paths, matched_plan_path=self.plan)

    def test_cli_renders_controlled_and_exports_episodes_with_explicit_inputs(self):
        common = [
            "--scan",
            str(self.scan),
            "--plan",
            str(self.plan),
            "--labels",
            str(self.labels),
            "--label-receipt",
            str(self.receipt),
            "--channels",
            "U",
        ]
        with redirect_stdout(io.StringIO()):
            rendered = main(["controlled", *common, "--output", str(self.root / "controlled"), "--caps", "1"])
            episodes = main(["episodes", *common, "--output", str(self.root / "episodes"), "--csv"])
        self.assertEqual(rendered["figures"], 2)
        self.assertEqual(episodes["table_rows"]["episode_metrics"], 2)
        self.assertTrue((self.root / "episodes" / "episode_metrics.csv").is_file())

    def test_cli_rejects_partial_certificate_before_reading_scan(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(
                [
                    "plot",
                    "--scan",
                    "/does-not-exist",
                    "--output",
                    str(self.root / "out"),
                    "--matched-plan",
                    str(self.plan),
                ]
            )


if __name__ == "__main__":
    unittest.main()
