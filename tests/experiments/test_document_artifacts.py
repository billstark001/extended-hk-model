"""Typed, bounded derived data shares its experiment database with observations."""

from copy import deepcopy

import numpy as np
import pytest

from common.experiments.artifacts import ARTIFACT_DOCUMENTS, ArtifactStage, DBArtifactCache
from common.storage.documents import DocumentStore
from common.storage.tables import ROW_DOCUMENT_CHUNKS, TABLE_CHUNK_ROWS
from experiments.paper_theory.evidence.observations import Tables


def test_row_chunks_preserve_types_order_and_optional_columns_without_files(tmp_path):
    database = tmp_path / "experiment.sqlite"
    with DocumentStore(database) as store:
        stage = ArtifactStage(store)
        count = TABLE_CHUNK_ROWS + 3

        def rows():
            for index in range(count):
                row = {"index": index, "confirmed": index % 2 == 0,
                       "missing": None, "nan": float("nan"), "seed": np.uint64(2**64 - 1)}
                if index >= TABLE_CHUNK_ROWS:
                    row["optional"] = "late"
                yield row

        stage.write("observations", rows())
        stage.put_summary({"count": count, "converged": True})
        stage.publish()
        assert len(stage.tables["observations"]["chunks"]) == 2
        assert stage.tables["observations"]["row_count"] == count
        assert all(len(chunk["rows"]) <= TABLE_CHUNK_ROWS for chunk in store.values(ROW_DOCUMENT_CHUNKS))
    assert [path.name for path in tmp_path.iterdir()] == ["experiment.sqlite"]
    with DocumentStore(database, readonly=True) as store:
        stage = ArtifactStage.load(store)
        rows = list(stage.rows("observations"))
        assert [row["index"] for row in rows] == list(range(count))
        assert rows[0]["confirmed"] is True and rows[1]["confirmed"] is False
        assert rows[0]["missing"] is None and np.isnan(rows[0]["nan"])
        assert rows[0]["seed"] == 2**64 - 1
        assert rows[0]["optional"] is None and rows[-1]["optional"] == "late"
        assert stage.get_summary() == {"count": count, "converged": True}


def test_stream_sink_uses_logical_table_names_and_bounded_buffers(tmp_path):
    with DocumentStore(tmp_path / "experiment.sqlite") as store:
        stage = ArtifactStage(store)
        with Tables(stage) as tables:
            for index in range(TABLE_CHUNK_ROWS + 1):
                tables.add("energy", {"step": index, "positive": True})
                assert max((len(rows) for rows in stage._pending.values()), default=0) < TABLE_CHUNK_ROWS
        assert stage.names() == ["energy"]
        assert list(stage.rows("energy"))[-1] == {"step": TABLE_CHUNK_ROWS, "positive": True}
        assert not list(tmp_path.glob("*.csv*"))


def test_failed_artifacts_never_publish_and_changed_chunks_recompute(tmp_path):
    with DocumentStore(tmp_path / "experiment.sqlite") as store:
        cache = DBArtifactCache(store)
        calls = []

        def failing(stage):
            stage.write("result", [{"x": 1}])
            raise RuntimeError("incomplete calculation")

        with pytest.raises(RuntimeError, match="incomplete"):
            cache.materialize("stats", {"input": 1}, failing)
        assert list(store.values(ARTIFACT_DOCUMENTS)) == []

        def producer(stage):
            calls.append(1)
            stage.write("result", [{"x": 1, "confirmed": True}])
            stage.put_summary({"complete": True})

        first = cache.materialize("stats", {"input": 1}, producer)
        baseline = first.fingerprints()
        assert cache.materialize("stats", {"input": 1}, producer).fingerprints() == baseline
        assert cache.computed == 1 and cache.hits == 1 and calls == [1]
        chunk = first.tables["result"]["chunks"][0]
        store.put(ROW_DOCUMENT_CHUNKS, chunk, {"columns": ["x"], "rows": [[9]]})
        repaired = cache.materialize("stats", {"input": 1}, producer)
        assert repaired.fingerprints() == baseline
        assert calls == [1, 1] and cache.computed == 2
        forced = DBArtifactCache(store, force=True)
        forced.materialize("stats", {"input": 1}, producer)
        assert forced.computed == 1 and forced.hits == 0


def test_cache_import_copies_only_referenced_artifacts_and_chunks(tmp_path):
    source, target = tmp_path / "source.sqlite", tmp_path / "target.sqlite"
    with DocumentStore(source) as store:
        cache = DBArtifactCache(store)
        cache.materialize("stats", {"source": "stable"}, lambda stage: stage.write("result", [{"seed": 2**64 - 1}]))
        store.put("observations", "raw", {"private": "original observations"})
        store.put(ROW_DOCUMENT_CHUNKS, "orphan", {"unreferenced": True})
        ArtifactStage(store).publish(namespace="theory-analysis", key="tables")
    with DocumentStore(source, readonly=True) as original, DocumentStore(target) as destination:
        cache = DBArtifactCache(destination)
        assert cache.import_from(original) == 1
        assert destination.get("observations", "raw") is None
        assert destination.get("theory-analysis", "tables") is None
        assert destination.get(ROW_DOCUMENT_CHUNKS, "orphan") is None
        result = cache.materialize("stats", {"source": "stable"}, lambda stage: pytest.fail("cache should be reused"))
        assert list(result.rows("result")) == [{"seed": 2**64 - 1}]
        assert cache.hits == 1
        assert cache.import_from(destination) == 0


def test_logical_hashes_are_independent_of_unrelated_database_writes(tmp_path):
    with DocumentStore(tmp_path / "experiment.sqlite") as store:
        cache = DBArtifactCache(store)
        first = cache.materialize("stats", {"source": "stable"}, lambda stage: stage.write("result", [{"x": 1.25}]))
        expected = first.fingerprints()
        store.put("observations", "additional-task", {"array": np.arange(16, dtype=np.float64)})
        second = cache.materialize("stats", {"source": "stable"}, lambda stage: pytest.fail("unrelated data invalidated cache"))
        assert second.fingerprints() == expected
        assert cache.hits == 1


def test_table_set_or_chunk_tampering_is_rejected(tmp_path):
    with DocumentStore(tmp_path / "experiment.sqlite") as store:
        stage = ArtifactStage(store)
        stage.write("result", [{"x": 1.0}])
        stage.publish()
        index = store.get("analysis-tables", "tables")
        changed = deepcopy(index)
        changed["summary"]["changed"] = True
        store.put("analysis-tables", "tables", changed)
        with pytest.raises(ValueError, match="content/hash mismatch"):
            ArtifactStage.load(store)
        store.put("analysis-tables", "tables", index)
        chunk = index["tables"]["result"]["chunks"][0]
        store.put(ROW_DOCUMENT_CHUNKS, chunk, {"columns": ["x"], "rows": [[2.0]]})
        with pytest.raises(ValueError, match="changed typed table chunk"):
            ArtifactStage.load(store)
