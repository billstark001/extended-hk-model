"""Exercise the SQLite plotting path without an entity response or CSV scan."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from common.io.json import atomic_json, sha
from common.io.references import resolve_path
from experiments.paper.reposting.natural_evolution.fixed_subset.plots import render_scan, scan_tables
from tests.experiments.fixed_subset_fixtures import complete_profile, write_store_fixture


class SQLitePlotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.scan = Path(self.temporary.name) / "scan"
        self.out = Path(self.temporary.name) / "plots"
        self.identity = dict(
            dataset="data2",
            run_id="a",
            policy="OpinionM9",
            pathway="PbS",
            p=0.0,
            alpha=0.1,
            q=0.01,
            replicate=1,
            history=0,
            identity_match=True,
            certified_source_terminal=2,
        )
        run = self.scan / "runs/data2__a"
        run.mkdir(parents=True)
        write_store_fixture(run, {channel: complete_profile(channel) for channel in ("U", "O", "P", "S")})
        atomic_json(self.scan / "scan_manifest.json", dict(selected=[self.identity]), compact=True)
        self.join = patch(
            "experiments.paper.reposting.natural_evolution.fixed_subset.plots.certified_pathways",
            return_value=({("data2", "a"): self.identity}, dict(selected=1, groups={"PbS": 1})),
        )
        self.join.start()
        self.addCleanup(self.join.stop)

    def test_aggregate_only_collection_supplies_current_tables(self):
        tables, context = scan_tables(self.scan, native_bins=3, normalized_bins=4)
        self.assertEqual(len(tables["plot_runs"]), 4)
        self.assertEqual(context["pathways"], ("PbS",))
        self.assertEqual([row["mean_n_agents"] for row in tables["plot_runs"]], [0.5] * 4)
        self.assertEqual(len(tables["time_checks"]), 8)
        for row in tables["time_checks"]:
            self.assertEqual(row["native_union_rounds"], row["binned_union_rounds"])
            self.assertEqual((row["formation"], row["loss"], row["regeneration"]), (0, 1, 1))
        self.assertTrue(all(row["n_uncertain"] == 0 for row in tables["time_runs"]))
        self.assertFalse(list(self.scan.rglob("native.json")))
        self.assertFalse(list(self.scan.rglob("*.csv")))

    def test_renderer_publishes_queryable_tables_and_zero_safe_figures(self):
        receipt = render_scan(self.scan, self.out, channels=("U",), native_bins=3, normalized_bins=4, rate="equal-run")
        self.assertEqual(receipt["figures"], 3)
        self.assertEqual(len(receipt["files"]), 6)
        self.assertFalse(list(self.out.glob("*.csv")))
        with closing(sqlite3.connect(self.out / "plot_tables.sqlite")) as connection:
            self.assertEqual(connection.execute("SELECT mean_n_agents FROM plot_runs").fetchone()[0], 0.5)
            self.assertEqual(connection.execute("SELECT count(*) FROM time_checks").fetchone()[0], 2)
        for row in receipt["files"]:
            self.assertFalse(Path(row["path"]).is_absolute())
            self.assertNotIn("\\", row["path"])
            path = resolve_path(row["path"], base=self.out)
            self.assertGreater(path.stat().st_size, 1000)
            self.assertEqual(sha(path), row["sha256"])

    def test_csv_is_explicit_export(self):
        render_scan(
            self.scan, self.out, channels=("U",), native_bins=3, normalized_bins=4, rate="equal-run", export_csv=True
        )
        self.assertTrue((self.out / "plot_runs.csv").exists())


if __name__ == "__main__":
    unittest.main()
