"""Cross-database primary snapshots retain evidence and reject ambiguous runs."""

import hashlib
import json

import numpy as np
import pytest

from common.storage.documents import DocumentStore
from ehk.domain import InputIdentity
from ehk.metrics.protocol import METRIC_REVISION, metric_protocol
from ehk.micro.scenarios import create_scenario_metadata
from experiments.paper.analysis.models import AnalysisProtocol
from experiments.paper.analysis.records import ScenarioStatistics, StatisticsStore
from experiments.paper.pathway_metrics import collection
from experiments.paper.pathway_metrics.primary_sources import statistics_documents


NAMESPACE = "ehk-paper-statistics-v3"


def document(origin="original-data2", name="one", *, analysis_id="formal", protocol=None):
    return {
        "analysis_id": analysis_id,
        "origin": origin,
        "name": name,
        "mode": "gradation",
        "protocol": protocol if protocol is not None else {"revision": 6, "endpoint_complement": True},
        "x_indices": np.array([0, 16], dtype=np.int64),
    }


def save(path, entries):
    with DocumentStore(path) as store:
        for key, value in entries:
            store.put(NAMESPACE, key, value)
        store.seal()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_split_batches_keep_per_database_snapshot_evidence_without_source_writes(tmp_path):
    primary, additional = tmp_path / "primary.sqlite", tmp_path / "data1.sqlite"
    save(primary, [("primary-key", document())])
    save(additional, [("additional-key", document("original-data1", "one"))])
    expected = {}
    for path in (primary, additional):
        with DocumentStore(path, readonly=True) as store:
            key, body, updated_ns = store.connection.execute(
                "SELECT key,body,updated_ns FROM documents WHERE namespace=?", (NAMESPACE,)
            ).fetchone()
            expected[path.resolve()] = (key, body, updated_ns)
    before = {path: digest(path) for path in (primary, additional)}

    snapshots = list(statistics_documents([primary, additional], analysis_id="formal"))

    assert {(item.document["origin"], item.document["name"]) for item in snapshots} == {
        ("original-data2", "one"), ("original-data1", "one")
    }
    assert {item.database for item in snapshots} == set(expected)
    for item in snapshots:
        assert (item.key, item.body, item.updated_ns) == expected[item.database]
        assert json.loads(item.body)["name"] == item.document["name"]
        np.testing.assert_array_equal(item.document["x_indices"], [0, 16])
    assert {path: digest(path) for path in (primary, additional)} == before


def test_duplicate_run_identity_is_rejected_even_when_documents_match(tmp_path):
    primary, duplicate = tmp_path / "primary.sqlite", tmp_path / "copy.sqlite"
    value = document()
    save(primary, [("first-key", value)])
    save(duplicate, [("different-key", value)])

    with pytest.raises(ValueError, match="[Dd]uplicate"):
        list(statistics_documents([primary, duplicate], analysis_id="formal"))


def test_selected_batches_must_share_the_recorded_analysis_protocol(tmp_path):
    primary, additional = tmp_path / "primary.sqlite", tmp_path / "data1.sqlite"
    save(primary, [("first", document())])
    save(additional, [("second", document("original-data1", protocol={"revision": 6, "endpoint_complement": False}))])

    with pytest.raises(ValueError, match="[Pp]rotocol"):
        list(statistics_documents([primary, additional], analysis_id="formal"))


def test_filtered_out_analyses_and_batches_do_not_make_the_selection_ambiguous(tmp_path):
    primary, additional = tmp_path / "primary.sqlite", tmp_path / "other.sqlite"
    save(primary, [
        ("selected", document()),
        ("old", document("original-data1", "old", analysis_id="obsolete")),
        ("outside", document("outside-batch", "outside")),
    ])
    save(additional, [
        ("old-copy", document("original-data1", "old", analysis_id="obsolete")),
        ("outside-copy", document("outside-batch", "outside")),
    ])

    snapshots = list(statistics_documents(
        [primary, additional], analysis_id="formal", origins=["original-data2"]
    ))

    assert [(item.database, item.key) for item in snapshots] == [(primary.resolve(), "selected")]


def save_statistics(path, origin, *, protocol=None):
    row = ScenarioStatistics(
        name="one", origin=origin, complete=True, metric_revision=METRIC_REVISION,
        endpoint_complement=True, step=16, pathway_integral=.5,
        metadata=create_scenario_metadata("one"),
        source=InputIdentity(directory=str(path.parent / origin), files=(),
                             fingerprint=f"raw-{origin}", identity_method="fixture"),
        p_index=np.array([.2, .8]), g_index=np.array([.3, .9]), h_index=np.array([.1, .7]),
    )
    with StatisticsStore(path) as store:
        store.put(row, analysis_id="formal", mode="gradation", protocol=protocol or AnalysisProtocol(
            metrics=metric_protocol(endpoint_complement=True), endpoint_complement=True,
        ))
        store.documents.seal()


def test_collection_references_keep_actual_source_database_and_selection_order(tmp_path):
    primary, additional = tmp_path / "primary.sqlite", tmp_path / "data1.sqlite"
    save_statistics(primary, "original-data2")
    save_statistics(additional, "original-data1")
    identities = [collection.RunIdentity("original-data1", "one"),
                  collection.RunIdentity("original-data2", "one")]
    before = {path: digest(path) for path in (primary, additional)}

    references = collection.load_primary([primary, additional], "formal", identities)

    assert [reference.identity for reference in references] == identities
    assert [reference.database for reference in references] == [str(additional.resolve()), str(primary.resolve())]
    assert [reference.source_fingerprint for reference in references] == ["raw-original-data1", "raw-original-data2"]
    assert {path: digest(path) for path in (primary, additional)} == before


def test_collection_rejects_a_selected_identity_found_in_both_databases(tmp_path):
    primary, duplicate = tmp_path / "primary.sqlite", tmp_path / "copy.sqlite"
    save_statistics(primary, "original-data2")
    save_statistics(duplicate, "original-data2")

    with pytest.raises(ValueError, match="[Dd]uplicate"):
        collection.load_primary([primary, duplicate], "formal", [collection.RunIdentity("original-data2", "one")])


def test_collection_rejects_different_recorded_protocols_across_selected_sources(tmp_path):
    primary, additional = tmp_path / "primary.sqlite", tmp_path / "data1.sqlite"
    save_statistics(primary, "original-data2")
    save_statistics(additional, "original-data1", protocol=AnalysisProtocol(
        metrics=metric_protocol(endpoint_complement=True), endpoint_complement=True,
        metadata_source="different-recorded-binding",
    ))
    identities = [collection.RunIdentity("original-data1", "one"),
                  collection.RunIdentity("original-data2", "one")]

    with pytest.raises(ValueError, match="[Pp]rotocol"):
        collection.load_primary([primary, additional], "formal", identities)
