"""Reviewed source graphs permit exact wrapper transitions, never fuzzy changes."""
from copy import deepcopy

import pytest

from common.io.json import atomic_json, fingerprint, sha
from experiments.paper.validation.pathway_metrics.alignment.portability import compatible_source_hashes


@pytest.fixture
def receipt(tmp_path, monkeypatch):
    old = {"model/src/ehk/metrics/state.py": "1" * 64,
           "model/experiments/paper/validation/pathway_metrics/collection.py": "2" * 64}
    new = {**old, "model/experiments/paper/validation/pathway_metrics/primary_sources.py": "3" * 64}
    document = {"schema": 1, "sources": [], "source_sets": [{"reason": "transport-only",
        "old": old, "new": new, "old_fingerprint": fingerprint(old), "new_fingerprint": fingerprint(new)}]}
    path = tmp_path / "compatibility.json"
    atomic_json(path, document)
    monkeypatch.setenv("EHK_SOURCE_COMPATIBILITY", str(path))
    return path, document, old, new


def test_exact_reviewed_graph_and_old_absolute_source_keys_are_accepted(receipt):
    path, _, old, new = receipt
    assert compatible_source_hashes(old, new) == sha(path)
    absolute = {"D:/Research/extended-hk-model/" + key.removeprefix("model/"): value for key, value in old.items()}
    assert compatible_source_hashes(absolute, new) == sha(path)


def test_unregistered_addition_removal_and_value_change_are_rejected(receipt):
    _, _, old, new = receipt
    for altered in ({**new, "model/src/unreviewed.py": "4" * 64},
                    {key: value for key, value in new.items() if not key.endswith("/metrics/state.py")},
                    {**new, "model/src/ehk/metrics/state.py": "5" * 64}):
        with pytest.raises(ValueError, match="unreviewed"):
            compatible_source_hashes(old, altered)


@pytest.mark.parametrize("fault", ["old_fingerprint", "new_fingerprint", "old_map", "new_map", "reason", "schema", "list", "bad_hash"])
def test_tampered_graph_metadata_is_rejected(receipt, fault):
    path, document, old, new = receipt
    changed = deepcopy(document)
    graph = changed["source_sets"][0]
    if fault in ("old_fingerprint", "new_fingerprint"):
        graph[fault] = "0" * 64
    elif fault in ("old_map", "new_map"):
        graph[fault.removesuffix("_map")]["model/src/ehk/metrics/state.py"] = "0" * 64
    elif fault == "reason":
        graph["reason"] = "allow-any-change"
    elif fault == "schema":
        changed["schema"] = True
    elif fault == "list":
        changed["source_sets"] = {}
    else:
        graph["new"]["model/src/ehk/metrics/state.py"] = "invalid"
        graph["new_fingerprint"] = fingerprint(graph["new"])
    atomic_json(path, changed)
    with pytest.raises(ValueError):
        compatible_source_hashes(old, new)


def test_graph_registration_does_not_hide_a_shared_source_change(receipt):
    path, document, old, new = receipt
    key = "model/experiments/paper/validation/pathway_metrics/collection.py"
    updated = {**new, key: "4" * 64}
    graph = document["source_sets"][0]
    graph.update(new=updated, new_fingerprint=fingerprint(updated))
    atomic_json(path, document)
    with pytest.raises(ValueError, match="unreviewed metric/reader source change"):
        compatible_source_hashes(old, updated)
    document["sources"].append({"repository_id": "model", "path": key.removeprefix("model/"),
        "old_sha256": old[key], "new_sha256": updated[key], "reason": "transport-only"})
    atomic_json(path, document)
    assert compatible_source_hashes(old, updated) == sha(path)


def test_comparison_graph_authenticates_added_sqlite_lifecycle_dependencies(tmp_path, monkeypatch):
    from experiments.paper.validation.pathway_metrics.collection import make_protocol

    binary = tmp_path / 'probe'
    binary.write_bytes(b'probe identity; no process is executed')
    current = make_protocol(binary, base=tmp_path).source_sha256
    helpers = {'model/src/common/storage/sqlite_lifecycle.py', 'model/src/ehk/analysis/sqlite_repairs.py'}
    assert helpers <= current.keys()
    old = {key: value for key, value in current.items() if key not in helpers}
    path = tmp_path / 'review.json'
    atomic_json(path, dict(schema=1, sources=[], source_sets=[dict(
        reason='transport-only', old=old, new=current,
        old_fingerprint=fingerprint(old), new_fingerprint=fingerprint(current),
    )]))
    monkeypatch.setenv('EHK_SOURCE_COMPATIBILITY', str(path))
    assert compatible_source_hashes(old, current) == sha(path)
    for key in helpers:
        edited = {**current, key: '0' * 64}
        with pytest.raises(ValueError, match='unreviewed'):
            compatible_source_hashes(old, edited)
