"""Hand-worked censoring/risk examples for bridge qualification episodes."""

from __future__ import annotations

import hashlib
import json
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

from common.survival import SurvivalObservation, product_limit
from ehk.bridges import Profile, Reader, UnavailableProductError, analyze_window
from ehk.bridges.episodes import summarize_episodes
from ehk.bridges.statistics import COUNTS, EXPOSURES
from ehk.bridges.types import EpisodeObservation


def write_collection(directory: Path, *, with_episodes: bool = True) -> None:
    """Two holders: first entry, loss, regeneration, unknown and recovery.

    The six unit intervals have A=[1,1,1,1,1,2], I=[0,1,1,0,0,0],
    never-seen=[1,0,0,0,0,0], Q=[0,0,0,1,1,0]. This is a manually
    frozen native-product example; the test asserts its independent totals.
    """
    directory.mkdir(parents=True)
    base = dict(scope="union", group_ids=[0, 0], epoch=1, channel="U", side=None)
    common = dict(base, population=2, **{field: 0 for field in COUNTS + EXPOSURES},
                  uncertain_formations=0, uncertain_losses=0, uncertain_regenerations=0,
                  closing=False)
    rows = [dict(common, step=0, interval_start=0, interval_end=0, active=1, initial_present=1)]
    data = [
        dict(step=1, active=1, active_holder_rounds=1, never_seen_holder_rounds=1,
             known_holder_rounds=2, formations=1, losses=1),
        dict(step=2, active=1, active_holder_rounds=1, seen_inactive_holder_rounds=1,
             known_holder_rounds=2, losses=1, regenerations=1),
        dict(step=3, active=2, active_holder_rounds=1, seen_inactive_holder_rounds=1,
             known_holder_rounds=2, regenerations=1),
        dict(step=4, active=1, active_holder_rounds=1, known_holder_rounds=1,
             unknown_holder_rounds=1, censored_episodes=1),
        dict(step=5, active=2, active_holder_rounds=1, known_holder_rounds=1,
             unknown_holder_rounds=1, initial_present=1),
        dict(step=6, active=2, active_holder_rounds=2, known_holder_rounds=2),
    ]
    rows.extend(dict(common, interval_start=row["step"]-1, interval_end=row["step"], **row) for row in data)
    rows.append(dict(common, step=6, interval_start=6, interval_end=6, active=2,
                     closing=True, censored_episodes=2))
    summary = dict(base, start=0, end=6,
                   **{field: sum(row[field] for row in rows) for field in COUNTS + EXPOSURES[:-1]})
    def episode(holder, start, end, *, left=False, right=False, reason="qualification_lost"):
        return dict(base, holder=holder, start=None if left else start, observed_start=start,
                    end=None if right else end, observation_end=end, left_censored=left,
                    right_censored=right, reason=reason, uncertain=False)
    episodes = [episode(1, 0, 1, left=True), episode(0, 1, 2),
                episode(1, 2, 3, right=True, reason="signal_unknown"),
                episode(0, 3, 6, right=True, reason="record_end"),
                episode(1, 5, 6, left=True, right=True, reason="record_end")]
    connection = sqlite3.connect(directory / "results.sqlite")
    connection.executescript("PRAGMA user_version=1;"
        "CREATE TABLE run_info(id INTEGER PRIMARY KEY,population,source_max_step,definition_version,branch_ledger_version,completed);"
        "CREATE TABLE symbols(id INTEGER PRIMARY KEY,value TEXT);"
        "CREATE TABLE domains(id INTEGER PRIMARY KEY,scope,g0,g1,epoch);"
        "INSERT INTO run_info VALUES(1,2,6,2,1,1);"
        "INSERT INTO domains VALUES(1,2,0,0,1);")
    symbols: dict[str, int] = {}
    tables = {"summaries": [summary], "step_stats": rows}
    if with_episodes:
        tables["episodes"] = episodes
    for table, source in tables.items():
        encoded = []
        for record in source:
            row = {key: value for key, value in record.items() if key not in ("scope", "group_ids", "epoch")}
            row.update(domain_id=1, channel=0, side=-1)
            if "reason" in row:
                reason = row["reason"]
                if reason not in symbols:
                    symbols[reason] = len(symbols)+1
                    connection.execute("INSERT INTO symbols VALUES(?,?)", (symbols[reason], reason))
                row["reason"] = symbols[reason]
            encoded.append(row)
        fields = list(dict.fromkeys(field for row in encoded for field in row))
        connection.execute(f'CREATE TABLE "{table}"(id INTEGER PRIMARY KEY,'
                           + ",".join(f'"{field}" INTEGER' for field in fields) + ")")
        connection.executemany(f'INSERT INTO "{table}"('
            + ",".join(f'"{field}"' for field in fields) + ") VALUES("
            + ",".join("?" for _ in fields) + ")",
            [tuple(row.get(field) for field in fields) for row in encoded])
    connection.commit()
    connection.close()
    path = directory / "results.sqlite"
    (directory / "metadata.json").write_text(json.dumps(dict(schema_version=1, completed=True,
        definition_version=2, branch_ledger_version=1, population=2, source_max_step=6,
        resolved_selection=dict(channels=["U"], scopes=["union"],
                                products=["summaries", "series"] + (["episodes"] if with_episodes else [])),
        files={"results.sqlite": dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())})), encoding="utf-8")


class ProductLimitTests(unittest.TestCase):
    def test_tied_failure_precedes_censoring_with_shared_risk(self):
        fit = product_limit([SurvivalObservation(2, True), SurvivalObservation(2, False),
                             SurvivalObservation(4, True)])
        self.assertAlmostEqual(fit.points[0].survival, 2/3)
        self.assertEqual(fit.points[0].risk_weight, 3)
        self.assertAlmostEqual(fit.restricted_mean(5).value, 2 + 2*(2/3))

    def test_censored_tail_is_not_extended_and_bounds_are_cohort_bounds(self):
        fit = product_limit([SurvivalObservation(2, False), SurvivalObservation(3, False)])
        result = fit.restricted_mean(4)
        self.assertEqual(result.status, "insufficient_followup")
        self.assertIsNone(result.value)
        self.assertEqual((result.lower, result.upper), (2.5, 4))
        self.assertEqual(fit.restricted_mean(3).value, 3)

    def test_all_failures_support_a_longer_restricted_mean(self):
        fit = product_limit([SurvivalObservation(0, True), SurvivalObservation(2, True)])
        self.assertEqual(fit.restricted_mean(16).value, 1)
        self.assertEqual(fit.restricted_mean(16).lower, fit.restricted_mean(16).upper)

    def test_empty_and_invalid_inputs_remain_distinct(self):
        self.assertEqual(product_limit([]).restricted_mean(16).status, "no_episodes")
        for row in (SurvivalObservation(-1, True), SurvivalObservation(1, 1),
                    SurvivalObservation(1, True, 0), SurvivalObservation(float("nan"), True)):
            with self.assertRaises(ValueError):
                product_limit([row])
        with self.assertRaises(ValueError):
            product_limit([]).restricted_mean(0)

    def test_holder_weights_prevent_a_flickering_holder_dominating(self):
        rows = [EpisodeObservation(0, 1, True, False, "loss", "formation"),
                EpisodeObservation(0, 1, True, False, "loss", "regeneration"),
                EpisodeObservation(1, 10, True, False, "loss", "formation")]
        holder, _ = summarize_episodes(rows, taus=[16])
        episode, _ = summarize_episodes(rows, taus=[16], weighting="episode")
        self.assertEqual(holder[0]["rmst"], 5.5)
        self.assertEqual(episode[0]["rmst"], 4)

    def test_fractional_weights_do_not_leave_a_spurious_survivor_tail(self):
        fit = product_limit(SurvivalObservation(1 + i % 2, True, 1/777)
                            for i in range(77_700))
        self.assertEqual(fit.points[-1].survival, 0)
        self.assertEqual(fit.restricted_mean(16).status, "estimated")
        self.assertAlmostEqual(fit.restricted_mean(16).value, 1.5)

    def test_survival_is_invariant_to_a_small_common_weight_scale(self):
        fit = product_limit([SurvivalObservation(2, True, 1e-30),
                             SurvivalObservation(2, False, 1e-30)])
        self.assertEqual(fit.points[0].survival, .5)
        self.assertEqual(fit.restricted_mean(4).status, "insufficient_followup")


class CollectionWindowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "collection"
        write_collection(self.directory)

    def test_constructor_closes_connection_when_schema_read_fails(self):
        connection = Mock()
        connection.execute.side_effect = sqlite3.DatabaseError("file is not a database")
        with patch("ehk.bridges.store.sqlite3.connect", return_value=connection):
            with self.assertRaisesRegex(sqlite3.DatabaseError, "not a database"):
                Reader(self.directory)
        connection.close.assert_called_once_with()

    def test_half_consumed_rows_can_close_after_reader_and_repeated_close(self):
        with Reader(self.directory) as reader:
            rows = reader.episodes()
            self.assertEqual(next(rows)["holder"], 1)
        reader.close()
        reader.close()
        rows.close()
        with self.assertRaisesRegex(sqlite3.ProgrammingError, "closed database"):
            reader.connection.execute("SELECT 1")

    def test_keyboard_interrupt_keeps_original_error_and_rows_close_cleanly(self):
        interruption = KeyboardInterrupt("consumer interrupted")
        with self.assertRaises(KeyboardInterrupt) as caught:
            with Reader(self.directory) as reader:
                rows = reader.episodes()
                next(rows)
                raise interruption
        self.assertIs(caught.exception, interruption)
        rows.close()

    def test_active_reader_cursor_errors_are_not_suppressed(self):
        with Reader(self.directory) as reader:
            for error_type in (sqlite3.ProgrammingError, sqlite3.OperationalError):
                with self.subTest(error_type=error_type):
                    cursor = MagicMock()
                    cursor.__iter__.return_value = iter(())
                    cursor.close.side_effect = error_type("cursor close failed")
                    with patch.object(reader, "connection") as connection:
                        connection.execute.return_value = cursor
                        with self.assertRaisesRegex(error_type, "cursor close failed"):
                            list(reader.episodes())
                    cursor.close.assert_called_once_with()

    def test_resuming_rows_after_reader_closed_still_reports_misuse(self):
        with Reader(self.directory) as reader:
            rows = reader.episodes()
            next(rows)
        with self.assertRaisesRegex(sqlite3.ProgrammingError, "closed database"):
            next(rows)

    def test_independent_risk_totals_and_unknowns(self):
        with Reader(self.directory) as reader:
            profile = Profile.from_store(reader)
            self.assertEqual(profile.first_epoch().summaries[0]["start"], 0)
            result = analyze_window(reader, "U", 0, 6, epoch=1, taus=[2, 4])
        window = result["window"]
        self.assertEqual((window["active_holder_rounds"], window["seen_inactive_holder_rounds"],
                          window["never_seen_holder_rounds"], window["unknown_holder_rounds"]), (7, 2, 1, 2))
        self.assertIsNone(window["mean_count"])
        self.assertEqual((window["mean_count_lower"], window["mean_count_upper"]), (7/6, 9/6))
        self.assertAlmostEqual(window["losses_conditional_per1000"], 2000/7)
        self.assertEqual(window["regenerations_conditional_per1000"], 1000)
        self.assertEqual(window["stock_flow_residual"], 0)
        self.assertEqual(result["episodes"]["entry_counts"], {"formation": 1, "regeneration": 2})
        self.assertEqual(result["episodes"]["n_left_censored"], 2)
        self.assertEqual(result["episodes"]["residual_origin_counts"], {"initial_present": 1, "unknown_recovery": 1})
        self.assertEqual(result["episodes"]["censor_reasons"], {"signal_unknown": 1, "record_end": 2})
        self.assertEqual(result["entry_survival"]["formation"][0]["rmst"], 1)
        self.assertEqual(result["entry_survival"]["regeneration"][0]["rmst"], 2)
        self.assertEqual(result["survival"][0]["rmst"], 1.75)
        self.assertEqual(result["survival"][1]["status"], "insufficient_followup")

    def test_end_loss_is_failure_and_entry_at_end_has_no_followup(self):
        with Reader(self.directory) as reader:
            result = analyze_window(reader, "U", 0, 2, epoch=1, taus=[1, 16])
        self.assertEqual(result["window"]["losses"], 2)
        self.assertEqual(result["window"]["regenerations"], 1)
        self.assertEqual(result["episodes"]["n_known_onset"], 1)
        self.assertEqual(result["episodes"]["n_excluded_boundary"], 1)
        self.assertEqual(result["survival"][1]["rmst"], 1)

    def test_window_left_boundary_does_not_reinclude_prior_loss(self):
        with Reader(self.directory) as reader:
            result = analyze_window(reader, "U", 1, 3, epoch=1, taus=[1, 2])
        self.assertEqual(result["episodes"]["n_left_censored"], 0)
        self.assertEqual(result["episodes"]["entry_counts"], {"formation": 1, "regeneration": 1})
        self.assertEqual(result["survival"][1]["status"], "insufficient_followup")

    def test_empty_window_and_zero_risk_are_not_zero_lifetimes(self):
        with Reader(self.directory) as reader:
            result = analyze_window(reader, "U", 0, 0, epoch=1, taus=[16])
        self.assertEqual(result["window"]["status"], "no_exposure")
        self.assertIsNone(result["window"]["mean_count"])
        self.assertIsNone(result["window"]["losses_conditional_per1000"])
        self.assertEqual(result["survival"][0]["status"], "no_episodes")

    def test_unselected_products_and_corrupt_bytes_fail(self):
        with Reader(self.directory) as reader:
            with self.assertRaises(UnavailableProductError):
                list(reader.events())
            with self.assertRaises(UnavailableProductError):
                list(reader.summaries(channel="P"))
        with (self.directory / "results.sqlite").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "differs from manifest"):
            Reader(self.directory)

    def test_missing_episodes_never_become_measured_empty_survival(self):
        path = self.directory.parent / "aggregate-only"
        write_collection(path, with_episodes=False)
        with Reader(path) as reader:
            with self.assertRaises(UnavailableProductError):
                analyze_window(reader, "U", 0, 6, epoch=1)

    def test_pair_side_filtering_is_not_a_global_union(self):
        path = self.directory / "results.sqlite"
        with closing(sqlite3.connect(path)) as connection:
            connection.execute("UPDATE domains SET scope=1,g0=7,g1=8")
            for table in ("summaries", "step_stats", "episodes"):
                connection.execute(f'UPDATE "{table}" SET side=0')
            connection.commit()
        manifest_path = self.directory / "metadata.json"
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        metadata["resolved_selection"]["scopes"] = ["pair"]
        metadata["files"]["results.sqlite"] = dict(bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        manifest_path.write_text(json.dumps(metadata), encoding="utf-8")
        with Reader(self.directory) as reader:
            result = analyze_window(reader, "U", 0, 6, scope="pair", epoch=1,
                                    group_ids=(7, 8), side=0, taus=[2])
            self.assertEqual(result["window"]["active_holder_rounds"], 7)
            self.assertEqual(list(reader.summaries(scope="pair", group_ids=(7, 8), side=None)), [])
            self.assertEqual(list(reader.summaries(scope="pair", group_ids=(7, 9), side=0)), [])
            with self.assertRaises(UnavailableProductError):
                Profile.from_store(reader, scope="union")


if __name__ == "__main__":
    unittest.main()
