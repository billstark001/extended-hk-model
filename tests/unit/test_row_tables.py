"""Streaming row storage, scalar preservation and SQL-filtered reads."""
import hashlib
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from common.storage.tables import RowTables


class RowTableTests(unittest.TestCase):
    def test_constructor_closes_connection_when_schema_read_fails(self):
        connection = Mock()
        connection.execute.side_effect = sqlite3.DatabaseError("file is not a database")
        with tempfile.TemporaryDirectory() as temporary:
            with patch("common.storage.tables.sqlite3.connect", return_value=connection):
                with self.assertRaises(sqlite3.DatabaseError):
                    RowTables(Path(temporary) / "broken.sqlite")
        connection.close.assert_called_once_with()

    def test_half_consumed_rows_can_close_after_owner_and_repeated_close(self):
        with tempfile.TemporaryDirectory() as temporary:
            with RowTables(Path(temporary) / "tables.sqlite") as tables:
                tables.append("observations", [dict(value=1), dict(value=2)])
                rows = tables.rows("observations")
                self.assertEqual(next(rows), dict(value=1))
            tables.close()
            tables.close()
            rows.close()
            with self.assertRaisesRegex(sqlite3.ProgrammingError, "closed database"):
                tables.connection.execute("SELECT 1")

    def test_keyboard_interrupt_keeps_original_error_and_rows_close_cleanly(self):
        with tempfile.TemporaryDirectory() as temporary:
            interruption = KeyboardInterrupt("consumer interrupted")
            with self.assertRaises(KeyboardInterrupt) as caught:
                with RowTables(Path(temporary) / "tables.sqlite") as tables:
                    tables.append("observations", [dict(value=1), dict(value=2)])
                    tables.commit()
                    rows = tables.rows("observations")
                    next(rows)
                    raise interruption
            self.assertIs(caught.exception, interruption)
            rows.close()

    def test_active_owner_cursor_errors_are_not_suppressed(self):
        with tempfile.TemporaryDirectory() as temporary:
            with RowTables(Path(temporary) / "tables.sqlite") as tables:
                tables.append("observations", [dict(value=1)])
                for error_type in (sqlite3.ProgrammingError, sqlite3.OperationalError):
                    with self.subTest(error_type=error_type):
                        cursor = MagicMock()
                        cursor.__iter__.return_value = iter(())
                        cursor.close.side_effect = error_type("cursor close failed")
                        with patch.object(tables, "connection") as connection:
                            connection.execute.return_value = cursor
                            with self.assertRaisesRegex(error_type, "cursor close failed"):
                                list(tables.rows("observations"))
                        cursor.close.assert_called_once_with()

    def test_resuming_rows_after_owner_closed_still_reports_misuse(self):
        with tempfile.TemporaryDirectory() as temporary:
            with RowTables(Path(temporary) / "tables.sqlite") as tables:
                tables.append("observations", [dict(value=1), dict(value=2)])
                rows = tables.rows("observations")
                next(rows)
            with self.assertRaisesRegex(sqlite3.ProgrammingError, "closed database"):
                next(rows)

    def test_readonly_backup_preserves_source_schema_and_exact_scalar_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.sqlite"
            destination = Path(temporary) / "nested" / "copy.sqlite"
            records = [dict(integer=2**60+3, real=1.25, text="桥", missing=None, blob=b"\x00\xff"),
                       dict(integer=-3, real=-.125, text="", missing="present", blob=b"")]
            with RowTables(source, schema_version=7) as tables:
                tables.append("observations", records)
                tables.index("observations", ("integer",))
            before = hashlib.sha256(source.read_bytes()).hexdigest()
            with RowTables(source, readonly=True, schema_version=7) as tables:
                expected = list(tables.rows("observations"))
                schema = list(tables.connection.execute("SELECT type,name,sql FROM sqlite_master ORDER BY name"))
                tables.backup(destination)
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), before)
            with RowTables(destination, readonly=True, schema_version=7) as tables:
                self.assertEqual(list(tables.rows("observations")), records)
                self.assertEqual(list(tables.rows("observations")), expected)
                self.assertEqual(list(tables.connection.execute(
                    "SELECT type,name,sql FROM sqlite_master ORDER BY name")), schema)

    def test_backup_rejects_same_path_and_uncommitted_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.sqlite"
            destination = Path(temporary) / "copy.sqlite"
            with RowTables(source) as tables:
                with self.assertRaisesRegex(ValueError, "differ from source"):
                    tables.backup(source.parent / "." / source.name)
                tables.append("observations", [dict(value=1)])
                with self.assertRaisesRegex(ValueError, "source transaction"):
                    tables.backup(destination)
                self.assertFalse(destination.exists())

    def test_backup_always_closes_destination_and_propagates_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            with RowTables(Path(temporary) / "source.sqlite") as tables:
                tables.append("data", [dict(value=1)])
                tables.commit()
                original_connect = sqlite3.connect
                for error in (None, sqlite3.OperationalError("backup failed")):
                    with self.subTest(error=error):
                        closed = []

                        class Target(sqlite3.Connection):
                            def close(self):
                                super().close()
                                closed.append(True)

                        class Source:
                            def __getattr__(self, name):
                                return getattr(connection, name)

                            def backup(self, target, **options):
                                if error is not None:
                                    raise error
                                return connection.backup(target, **options)

                        connection = tables.connection
                        with patch.object(tables, "connection", Source()):
                            with patch("common.storage.sqlite_lifecycle.sqlite3.connect",
                                       side_effect=lambda *args, **kwargs: original_connect(*args, **kwargs, factory=Target)):
                                destination = Path(temporary) / ("success.sqlite" if error is None else "failure.sqlite")
                                if error is None:
                                    tables.backup(destination)
                                else:
                                    with self.assertRaisesRegex(sqlite3.OperationalError, "backup failed"):
                                        tables.backup(destination)
                                    self.assertFalse(destination.exists())
                        self.assertEqual(closed, [True])

    def test_many_records_are_rows_and_optional_fields_are_not_dropped(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tables.sqlite"
            def records():
                for index in range(10_000):
                    row = dict(run=index, value=index/2, label="one")
                    if index > 5000:
                        row["later"] = 17
                    yield row
            with RowTables(path) as tables:
                self.assertEqual(tables.append("observations", records(), batch_size=31), 10_000)
                self.assertEqual(tables.count("observations"), 10_000)
                tables.index("observations", ("run",))
                traced = []
                tables.connection.set_trace_callback(traced.append)
                selected = list(tables.rows("observations", filters={"run": (2, 9999)}))
                self.assertEqual([row["value"] for row in selected], [1., 4999.5])
                self.assertIsNone(selected[0]["later"])
                self.assertEqual(selected[1]["later"], 17)
                self.assertTrue(any(" WHERE " in query and '"run" IN' in query for query in traced))
                self.assertEqual(tables.export_csv("observations", Path(temporary) / "data.csv"), 10_000)
            with closing(sqlite3.connect(path)) as connection:
                self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 2)
                self.assertIsNone(connection.execute("SELECT name FROM sqlite_master WHERE name='documents'").fetchone())
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0], 10_000)
            with RowTables(path, readonly=True) as tables:
                self.assertEqual(list(tables.rows("observations", filters={"later": None}))[0]["run"], 0)

    def test_prior_document_schema_is_not_silently_opened_as_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tables.sqlite"
            with closing(sqlite3.connect(path)) as connection:
                connection.execute("CREATE TABLE documents(payload TEXT)")
                connection.commit()
            with self.assertRaisesRegex(ValueError, "schema differs"):
                RowTables(path)


if __name__ == "__main__":
    unittest.main()
