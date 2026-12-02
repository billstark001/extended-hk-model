import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from common.io.json import atomic_json
from experiments.paper.reposting.natural_evolution.fixed_subset.controlled import common_window, controlled_tables
from tests.experiments.fixed_subset_fixtures import complete_profile, write_store_fixture


class ControlledAggregateTests(unittest.TestCase):
    def test_common_windows_keep_origins_and_zero_first_epoch(self):
        a, b = dict(start=5, end=15), dict(start=8, end=20)
        self.assertEqual(common_window(a, b, 64, "epoch_relative_common"), (5, 8, 10))
        self.assertEqual(common_window(a, b, 64, "absolute_overlap"), (8, 8, 7))
        self.assertIsNone(common_window(dict(start=5, end=5), b, 64, "epoch_relative_common"))
        self.assertIsNone(common_window(a, dict(start=20, end=25), 64, "absolute_overlap"))

    def test_fixed_parameters_and_original_risks_in_sqlite_pair(self):
        with tempfile.TemporaryDirectory() as temporary:
            scan = Path(temporary)
            base = dict(
                dataset="data2",
                policy="OpinionM9",
                alpha=0.1,
                q=0.01,
                replicate=2,
                history=0,
                pathway="PbS",
                identity_match=True,
                certified_source_terminal=2,
            )
            low, high = dict(base, run_id="a", p=0.0), dict(base, run_id="b", p=0.5)
            atomic_json(scan / "scan_manifest.json", dict(selected=[low, high]), compact=True)
            for identity in (low, high):
                write_store_fixture(
                    scan / "runs" / (identity["dataset"] + "__" + identity["run_id"]),
                    {channel: complete_profile(channel) for channel in ("U", "O", "P", "S")},
                )
            joined = {(row["dataset"], row["run_id"]): row for row in (low, high)}
            with patch(
                "experiments.paper.reposting.natural_evolution.fixed_subset.controlled.certified_pathways",
                return_value=(joined, {}),
            ):
                tables, context = controlled_tables(scan, caps=(1, 3))
            self.assertEqual(len(tables["coverage"]), 4)
            self.assertEqual({row["window_rounds"] for row in tables["coverage"]}, {1, 2})
            self.assertEqual(context["matching"], ("dataset", "alpha", "q", "policy", "replicate", "history"))
            for row in tables["paired_deltas"]:
                self.assertEqual(row["delta"], 0 if row["p0"] is not None else None)
            for row in tables["controlled_windows"]:
                self.assertEqual(row["formations"], 0)
                self.assertEqual(row["never_seen_holder_rounds"], 0)
                self.assertIsNone(row["formations_conditional_per1000"])

    def test_changed_completed_pathway_is_coverage_exclusion(self):
        with tempfile.TemporaryDirectory() as temporary:
            scan = Path(temporary)
            base = dict(
                dataset="data2",
                policy="OpinionM9",
                alpha=0.1,
                q=0.01,
                replicate=2,
                history=0,
                identity_match=True,
                certified_source_terminal=2,
            )
            records = [dict(base, run_id="a", p=0.0, pathway="PbS"), dict(base, run_id="b", p=0.5, pathway="SbP")]
            atomic_json(scan / "scan_manifest.json", dict(selected=records), compact=True)
            for row in records:
                write_store_fixture(scan / "runs" / (row["dataset"] + "__" + row["run_id"]), {"U": complete_profile()})
            with patch(
                "experiments.paper.reposting.natural_evolution.fixed_subset.controlled.certified_pathways",
                return_value=({(r["dataset"], r["run_id"]): r for r in records}, {}),
            ):
                tables, _ = controlled_tables(scan, channels=("U",), caps=(1,))
            self.assertFalse(tables["paired_deltas"])
            self.assertEqual({row["reason"] for row in tables["coverage"]}, {"pathway_changed"})


if __name__ == "__main__":
    unittest.main()
