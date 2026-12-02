import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from common.io.json import atomic_json
from ehk.bridges.store import UnavailableProductError
from experiments.paper.reposting.natural_evolution.fixed_subset.episodes import analyze_episodes, episode_tables
from tests.experiments.fixed_subset_fixtures import complete_profile, write_store_fixture


class EpisodeCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.scan = Path(self.temporary.name) / "scan"
        self.out = Path(self.temporary.name) / "out"
        self.scan.mkdir()
        self.identity = dict(
            dataset="data2",
            run_id="r",
            policy="OpinionM9",
            pathway="PbS",
            p=0.5,
            alpha=0.1,
            q=0.01,
            replicate=1,
            history=0,
            identity_match=True,
            certified_source_terminal=2,
        )
        atomic_json(self.scan / "scan_manifest.json", dict(selected=[self.identity]), compact=True)
        self.directory = self.scan / "runs/data2__r"
        self.join = patch(
            "experiments.paper.reposting.natural_evolution.fixed_subset.episodes.certified_pathways",
            return_value=({("data2", "r"): self.identity}, {}),
        )
        self.join.start()
        self.addCleanup(self.join.stop)

    @staticmethod
    def episodes(channel):
        base = dict(scope="union", group_ids=[0, 0], epoch=1, channel=channel, side=None, holder=0, uncertain=False)
        return [
            dict(
                base,
                start=None,
                observed_start=0,
                end=1,
                observation_end=1,
                left_censored=True,
                right_censored=False,
                reason="qualification_lost",
            ),
            dict(
                base,
                start=2,
                observed_start=2,
                end=None,
                observation_end=2,
                left_censored=False,
                right_censored=True,
                reason="record_end",
            ),
        ]

    def test_selected_episode_product_preserves_censoring_and_overlap(self):
        channels = ("U", "O", "P", "S")
        write_store_fixture(
            self.directory,
            {channel: complete_profile(channel) for channel in channels},
            products=("summaries", "episodes"),
            episodes={channel: self.episodes(channel) for channel in channels},
        )
        tables, _ = episode_tables(self.scan)
        self.assertEqual(len(tables["episode_metrics"]), 4)
        for row in tables["episode_metrics"]:
            self.assertEqual(
                (row["episodes"], row["left_censored_episodes"], row["right_censored_episodes"]), (2, 1, 1)
            )
            self.assertEqual(row["active_holder_rounds"], 1)
            self.assertEqual(row["mean_observed_duration"], 0.5)
            self.assertIsNone(row["formation_density_per1000"])
            self.assertEqual(row["loss_density_per1000"], 1000.0)
        overlap = tables["opinion_post_overlap"][0]
        self.assertEqual(
            (overlap["both_holder_rounds"], overlap["opinion_only_holder_rounds"], overlap["post_only_holder_rounds"]),
            (1, 0, 0),
        )
        receipt = analyze_episodes(self.scan, self.out)
        self.assertEqual(receipt["status"], "passed")
        with closing(sqlite3.connect(self.out / "episode_tables.sqlite")) as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM episode_metrics").fetchone()[0], 4)
        self.assertFalse(list(self.out.glob("*.csv")))

    def test_uncollected_episode_product_is_unavailable(self):
        write_store_fixture(self.directory, {"U": complete_profile()})
        with self.assertRaisesRegex(UnavailableProductError, "requires a collection selecting episodes"):
            episode_tables(self.scan, channels=("U",))

    def test_invalid_censoring_does_not_become_observed_death(self):
        episodes = self.episodes("U")
        episodes[-1]["end"] = 2
        write_store_fixture(
            self.directory, {"U": complete_profile()}, products=("summaries", "episodes"), episodes={"U": episodes}
        )
        with self.assertRaisesRegex(ValueError, "boundaries contradict censoring"):
            episode_tables(self.scan, channels=("U",))


if __name__ == "__main__":
    unittest.main()
