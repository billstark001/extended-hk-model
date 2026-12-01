"""Corpus identity and source transformations, independent of database adapters."""

import hashlib
import json
from pathlib import Path
import sqlite3
from dataclasses import replace

import numpy as np
import pytest

from common.io.json import atomic_json
from common.storage.documents import DocumentStore
from ehk.analysis.storage import StudyStore
from ehk.domain import freeze_plan, to_wire
from experiments.storage_benchmark import corpus
from tests.experiments import recommendation_fixtures as f


def _array_digest(value):
    if isinstance(value, np.ndarray):
        return [str(value.dtype), value.shape, hashlib.sha256(value.tobytes()).hexdigest()]
    if isinstance(value, dict):
        return {key: _array_digest(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_array_digest(item) for item in value]
    return value


def _frozen_source_files(tmp_path):
    study = tmp_path / "staged"
    full = f.plan()
    plan = freeze_plan(study / "plan.json", replace(full, tasks=full.tasks[:1]))
    observation = f.arm(endpoints=(f.point(0, separation=.2),
        f.point(16, separation=.4, counters=replace(f.exposure(), rewires=3))),
        opinions=(-.5, .5), raw_record="raw/fixture")
    with StudyStore(study) as store:
        store.put_task(plan.tasks[0], replace(f.staged(), reference=observation), plan=plan)
    schema = tmp_path / "stats.sqlite"
    with DocumentStore(schema) as store:
        store.put("statistics", "one", dict(name="fixture_full", metadata=to_wire(plan.tasks[0].metadata),
                  protocol={"verification": "real-schema-template"}, source={"directory": "original", "files": []}))
    probes = tmp_path / "probes"
    probes.mkdir()
    shapes = {"z_force": [11, 201], "a_force": [3, 7], "x": [201], "potential": [11, 201]}
    np.savez(probes / "counterfactual_probe_baseline.npz", **{key: np.zeros(shape) for key, shape in shapes.items()})
    return corpus.SourcePaths(schema, study, probes), plan


@pytest.fixture
def fixture_sources(tmp_path, monkeypatch):
    paths, plan = _frozen_source_files(tmp_path)
    metadata = to_wire(plan.tasks[0].metadata)
    tasks = [
        {
            "id": f"s_fixture_{index}",
            "mode": "confidence_boundary"
            if index < 1600
            else "main_scan"
            if index < 13888
            else "pathway_cases"
            if index < 13899
            else "closure_comparison",
            "metadata": metadata,
        }
        for index in range(corpus.FULL_PAPER_COUNT)
    ]
    with StudyStore(paths.study, readonly=True) as store:
        actual = to_wire(store.get_task(plan.tasks[0], plan))
    sources = {
        "tasks": tasks,
        "schema": {
            "protocol": {"verification": "real-schema-template"},
            "source": {"directory": "original", "files": [{"sha256": "real-source"}]},
        },
        "actual_ids": [plan.tasks[0].id],
        "actual_study": str(paths.study),
        "actual_plan": to_wire(plan),
        "actual_tasks": {plan.tasks[0].id: to_wire(plan.tasks[0])},
        "actual_protocol": to_wire(plan.protocol),
        "provenance": {
            "actual_records": [{"task_id": plan.tasks[0].id, "document_sha256": corpus._identity(actual)}],
            "actual_plan": corpus._source(paths.study / "plan.json"),
            "observed_reference_lengths": {2: 1},
            "observed_branch_lengths": {},
        },
        "lengths": np.array([33, 129]),
        "length_probabilities": np.array([3824, 496]) / 4320,
        "final_opinion_size": 500,
        # Deliberately nonalphabetical. Both differently shaped grids consume
        # RNG, so JSON key sorting must not reassign their random samples.
        "probe_shapes": {"z_force": [11, 201], "a_force": [3, 7], "x": [201], "potential": [11, 201]},
    }
    monkeypatch.setattr(corpus, "load_sources", lambda: sources)
    return sources


def test_original_scale_and_versioned_identity_are_explicit(fixture_sources):
    assert corpus.get_profile("actual_available")["count"] == 1
    assert corpus.get_profile("full_paper")["count"] == 14099
    versioned = corpus.get_profile("versioned_2x")
    assert versioned["count"] == 28198
    assert versioned["data_kind"] == "research-scale_calibrated_synthetic"
    assert any("not simulations" in item for item in versioned["assumptions"])
    first = corpus.document_at(0, "full_paper")
    assert _array_digest(first) == _array_digest(corpus.document_at(0, "versioned_2x"))
    revised = corpus.document_at(14099, "versioned_2x")
    assert first["_id"] != revised["_id"]
    assert first["name"] == revised["name"]
    assert first["analysis_id"] != revised["analysis_id"]
    assert not np.array_equal(first["payload"]["final_opinions"], revised["payload"]["final_opinions"])


def test_document_regeneration_is_order_independent_and_mutation_safe(fixture_sources):
    before = _array_digest(corpus.document_at(12))
    different = corpus.document_at(13)
    assert before != _array_digest(different)
    document = corpus.document_at(12)
    document["metadata"]["HKParams"]["Influence"] = 999
    document["protocol"]["verification"] = "changed"
    document["payload"]["final_opinions"][:] = 999
    assert _array_digest(corpus.document_at(12)) == before
    assert "synthetic" in corpus.document_at(12)["protocol"]["verification"]


def test_payload_shapes_use_measured_sizes_and_mechanism_grids(fixture_sources):
    document = corpus.document_at(0)
    payload = document["payload"]
    assert payload["final_opinions"].shape == (500,)
    assert payload["p_index"].dtype == np.dtype("float64")
    assert len(payload["x_indices"]) in (33, 129)
    assert np.all(np.diff(payload["x_indices"]) > 0)
    mechanism = corpus.document_at(13888)
    assert mechanism["payload"]["force_probe.potential"].shape == (11, 201)
    assert mechanism["payload"]["force_probe.x"].shape == (201,)
    assert all(isinstance(value, np.ndarray) for value in mechanism["payload"].values())
    assert len(list(corpus.iter_documents(limit=3))) == 3


def test_actual_profile_preserves_observed_values_and_measure_names(fixture_sources):
    document = corpus.document_at(0, "actual_available")
    assert document["source"]["kind"] == "actual_exported_summary"
    assert document["metadata"] == fixture_sources["actual_tasks"][fixture_sources["actual_ids"][0]]["metadata"]
    np.testing.assert_array_equal(document["payload"]["reference.final_opinions"], [-0.5, 0.5])
    observations = document["payload"]
    np.testing.assert_array_equal(observations["reference.step"], [0, 16])
    np.testing.assert_array_equal(observations["reference.pathway.separation"], [0.2, 0.4])
    np.testing.assert_array_equal(observations["reference.exposure.rewires"], [0, 3])
    assert "p_index" not in document["payload"]
    assert document["source"]["raw_records_not_loaded"] == ["raw/fixture"]


def test_actual_source_mutation_is_detected(fixture_sources):
    path = Path(fixture_sources["actual_study"]) / "analysis.sqlite"
    with sqlite3.connect(path) as database:
        database.execute("UPDATE documents SET body=json_set(body, '$.observation.final_opinions[0]', .9) "
                         "WHERE namespace='ehk-study-arms-v1'")
    with pytest.raises(ValueError, match="changed after inventory"):
        corpus.document_at(0, "actual_available")


def _source_pack_roundtrip(sources, path):
    """Match prepare's atomic_json and worker's source-pack type restoration."""
    packed = dict(sources)
    packed["lengths"] = sources["lengths"].tolist()
    packed["length_probabilities"] = sources["length_probabilities"].tolist()
    atomic_json(path, packed)
    restored = json.loads(path.read_text())
    restored["lengths"] = np.asarray(restored["lengths"], dtype=np.int64)
    restored["length_probabilities"] = np.asarray(restored["length_probabilities"], dtype=float)
    return restored


def _payload_signatures(document):
    """Independent signatures for each array, without the benchmark codec."""
    return {
        name: {
            "dtype": array.dtype.str,
            "shape": array.shape,
            "bytes_sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
        }
        for name, array in document["payload"].items()
    }


def test_sorted_source_pack_preserves_each_array_and_revision(fixture_sources, tmp_path, monkeypatch):
    cases = [
        (0, "full_paper"),
        (1599, "full_paper"),
        (1600, "full_paper"),
        (13887, "full_paper"),
        (13888, "full_paper"),
        (13898, "full_paper"),
        (13899, "full_paper"),
        (14098, "full_paper"),
        (14099, "versioned_2x"),
        (27987, "versioned_2x"),
        (27997, "versioned_2x"),
        (28197, "versioned_2x"),
        (0, "actual_available"),
    ]
    before = {(index, profile): corpus.document_at(index, profile) for index, profile in cases}
    restored = _source_pack_roundtrip(fixture_sources, tmp_path / "sources-pack.json")
    assert list(fixture_sources["probe_shapes"]) != list(restored["probe_shapes"])
    assert list(restored["probe_shapes"]) == sorted(fixture_sources["probe_shapes"])
    assert restored["lengths"].dtype == np.dtype("int64")
    assert restored["length_probabilities"].dtype == np.dtype("float64")
    assert restored["actual_ids"] == fixture_sources["actual_ids"]
    monkeypatch.setattr(corpus, "load_sources", lambda: restored)
    for index, profile in cases:
        after = corpus.document_at(index, profile)
        expected = before[index, profile]
        assert _payload_signatures(after) == _payload_signatures(expected), (index, profile)
        assert _array_digest(after) == _array_digest(expected), (index, profile)
    assert _payload_signatures(corpus.document_at(13888, "versioned_2x")) == _payload_signatures(
        before[13888, "full_paper"]
    )
    assert _payload_signatures(before[13888, "full_paper"]) != _payload_signatures(before[27987, "versioned_2x"])


def test_mechanism_generation_ignores_reversed_shape_dictionary(fixture_sources, monkeypatch):
    indices = (13888, 13898, 27987, 27997)
    before = {index: corpus.document_at(index, "versioned_2x") for index in indices}
    reversed_sources = {
        **fixture_sources,
        "probe_shapes": dict(reversed(list(fixture_sources["probe_shapes"].items()))),
    }
    monkeypatch.setattr(corpus, "load_sources", lambda: reversed_sources)
    for index in indices:
        after = corpus.document_at(index, "versioned_2x")
        assert _payload_signatures(after) == _payload_signatures(before[index]), index
        names = [name for name in after["payload"] if name.startswith("force_probe.")]
        assert names == sorted(names)


@pytest.mark.parametrize("index", [-1, 14099, True, 1.5])
def test_invalid_indices_fail_instead_of_wrapping(index, fixture_sources):
    with pytest.raises(IndexError):
        corpus.document_at(index)


def test_invalid_profiles_and_limits_fail(fixture_sources):
    with pytest.raises(ValueError):
        corpus.get_profile("imaginary")
    with pytest.raises(ValueError):
        list(corpus.iter_documents(limit=-1))


def test_explicit_sqlite_sources_prepare_every_typed_family_and_source_pack(tmp_path):
    from collections import Counter
    from experiments.storage_benchmark import run as driver

    paths, plan = _frozen_source_files(tmp_path)
    original_hashes = {path: corpus._sha(path) for path in (
        paths.schema_database, paths.study / "plan.json", paths.study / "analysis.sqlite")}
    sources = corpus.load_sources(paths)
    assert Counter(task["mode"] for task in sources["tasks"]) == {
        "confidence_boundary": 1600, "main_scan": 12288, "pathway_cases": 11, "closure_comparison": 200}
    assert sources["actual_ids"] == [plan.tasks[0].id]
    json.dumps(sources["tasks"])  # Real typed tasks and nested metadata are fully serialized.
    mechanism = next(i for i, task in enumerate(sources["tasks"]) if task["mode"] == "pathway_cases")
    assert corpus.document_at(mechanism, sources=sources)["payload"]["force_probe.a_force"].shape == (3, 7)
    actual = corpus.document_at(0, "actual_available", sources=sources)
    np.testing.assert_array_equal(actual["payload"]["reference.pathway.separation"], [.2, .4])
    campaign = tmp_path / "campaign"
    frozen = driver.prepare(campaign, tmp_path / "vendor", limit=1, repetitions=1, source_paths=paths)
    assert frozen["source_pack_preflight"]["checked_documents"] >= 33
    assert frozen["profiles"]["actual_available"]["count"] == 1
    assert frozen["profiles"]["full_paper"]["corpus_revision"] == "research-storage-corpus-v3"
    assert driver._unpack_sources(frozen["sources_pack"])["actual_ids"] == sources["actual_ids"]
    assert {path: corpus._sha(path) for path in original_hashes} == original_hashes


def test_sources_require_explicit_paths_and_frozen_sqlite(tmp_path):
    with pytest.raises(ValueError, match="explicit --schema-database"):
        corpus.load_sources()
    paths, _ = _frozen_source_files(tmp_path)
    with sqlite3.connect(paths.schema_database) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("UPDATE documents SET updated_ns=updated_ns+1")
        writer.commit()
        with pytest.raises(ValueError, match="frozen SQLite backup"):
            corpus.load_sources(paths)
    with pytest.raises(FileNotFoundError, match="unavailable"):
        corpus.load_sources(replace(paths, study=tmp_path / "missing"))
