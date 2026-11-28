"""Streaming row storage, scalar preservation and SQL-filtered reads."""
from pathlib import Path
from contextlib import closing
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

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
