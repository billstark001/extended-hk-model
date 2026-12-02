import tempfile
import unittest
from pathlib import Path

from common.io.json import atomic_json, sha
from experiments.paper.reposting.natural_evolution.fixed_subset.controlled import controlled_tables
from experiments.paper.reposting.natural_evolution.fixed_subset.pathway_evidence import matched_pathways
from experiments.paper.reposting.natural_evolution.fixed_subset.plots import certified_pathways, render_scan
from tests.experiments.fixed_subset_fixtures import complete_profile, write_store_fixture


class MatchedPathwayAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.scan = self.root / "scan"
        self.scan.mkdir()
        self.plan_path = self.root / "matched_plan.json"
        self.receipt_path = self.root / "identity_receipt.json"
        base = dict(
            dataset="data2",
            alpha=0.1,
            q=0.01,
            policy="OpinionM9",
            replicate=4,
            history=0,
            metric_revision=6,
            pathway_group="PbS",
            I_w=0.3,
            formal_source_fingerprint="certified-source",
            source_fingerprint_at_selection=[dict(name="saved-state", bytes=1, mtime_ns=2)],
            expected_completed_updates=2,
        )
        self.records = [
            dict(base, run_id="outside_original_sample_a", p=0.0),
            dict(base, run_id="outside_original_sample_b", p=0.5),
        ]
        atomic_json(self.plan_path, dict(records=self.records), compact=True)
        details = [
            dict(
                dataset=row["dataset"],
                run_id=row["run_id"],
                I_w=row["I_w"],
                pathway="PbS",
                terminal_updates=2,
                formal_source_fingerprint=row["formal_source_fingerprint"],
                source_stat_files=1,
            )
            for row in self.records
        ]
        self.receipt = dict(status="passed", original_frozen_plan_sha256=sha(self.plan_path), details=details)
        atomic_json(self.receipt_path, self.receipt, compact=True)
        atomic_json(self.scan / "scan_manifest.json", dict(selected=self.records), compact=True)
        for row in self.records:
            write_store_fixture(self.scan / "runs" / (row["dataset"] + "__" + row["run_id"]), {"U": complete_profile()})

    def test_explicit_adapter_supports_current_plots_and_controlled_windows(self):
        evidence = dict(matched_plan_path=self.plan_path, matched_identity_receipt_path=self.receipt_path)
        joined, receipt = certified_pathways(self.records, **evidence)
        self.assertEqual(len(joined), 2)
        self.assertEqual(receipt["adapter"], "authenticated_matched_plan")
        result = render_scan(self.scan, self.root / "plots", channels=("U",), rate="equal-run", **evidence)
        self.assertEqual(result["selected_runs"], 2)
        self.assertEqual(result["pathway_certification"]["matched_plan_sha256"], sha(self.plan_path))
        tables, _ = controlled_tables(self.scan, channels=("U",), caps=(1,), **evidence)
        self.assertEqual(len(tables["controlled_windows"]), 4)
        self.assertEqual({row["delta"] for row in tables["paired_deltas"] if row["p0"] is not None}, {0})

    def test_adapter_rejects_plan_receipt_or_selected_identity_drift(self):
        changed = [dict(self.records[0], alpha=0.2)]
        with self.assertRaisesRegex(ValueError, "design differs"):
            matched_pathways(changed, self.plan_path, self.receipt_path)
        changed = [dict(self.records[0], source_fingerprint_at_selection=[])]
        with self.assertRaisesRegex(ValueError, "selected-file identity"):
            matched_pathways(changed, self.plan_path, self.receipt_path)
        self.receipt["original_frozen_plan_sha256"] = "different"
        atomic_json(self.receipt_path, self.receipt, compact=True)
        with self.assertRaisesRegex(ValueError, "not bound"):
            matched_pathways(self.records, self.plan_path, self.receipt_path)

    def test_both_explicit_paths_are_required(self):
        with self.assertRaisesRegex(ValueError, "both its plan and identity receipt"):
            certified_pathways(self.records, matched_plan_path=self.plan_path)


if __name__ == "__main__":
    unittest.main()
