"""Immutable microscopic evidence with separately authenticated pair producers."""

import json
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from common.io.json import atomic_json, fingerprint, sha
from common.io.records import content_fingerprint, read_record, write_record
from common.runtime.failures import ProtocolError
from theory.parameters import Parameters
from theory.runtime import pair_overlay as overlay


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    source = tmp_path / "source"
    p = Parameters(bins=3, population=24, degree=3, recommendations=4, alpha=.1, horizon=.2, record_tau=.1, quadrature=3)
    binding = {"binary_sha256": "1" * 64, "request_schema_sha256": "2" * 64, "producer_note": "original microscopic producer"}
    atomic_json(source / "micro" / "binding.json", binding)
    frames = [{"step": i, "time": i, "exact_node_energy": .5 - .1 * i, "exact_edge_energy": .6 - .1 * i} for i in range(3)]
    pair_frames = [{"step": i, "time": i, "node_energy": .5, "edge_energy": .5} for i in range(3)]
    pair_identity = {"parameters": p.to_dict(), "request_options": {}, "initial_seed": 17, "initial": 0,
                     "selection": "weighted", "binding": binding}
    pair_key = fingerprint(pair_identity)
    pair_path = source / "micro" / "pairs" / (pair_key + ".msgpack.lz4")
    write_record(pair_path, {"id": pair_key, **pair_identity}, {
        "initial_hash": "ab" * 32, "projection_l1": 0,
        "pair": {"frames": pair_frames, "diagnostics": {"max_node_mass_residual": 0, "max_fixed_degree_residual": 0}},
    })
    paths = []
    for branch in range(2):
        task = {"kind": "micro", "parameters": p.to_dict(), "request_options": {},
                "initial_seed": 17, "process_seed": 91 + branch, "initial": 0, "branch": branch,
                "selection": "weighted", "roles": ["population"], "id": f"old-{branch}"}
        path = source / "micro" / "raw" / (task["id"] + ".msgpack.lz4")
        write_record(path, task, {"frames": deepcopy(frames), "initial_hash": "ab" * 32,
            "projection_l1": 0, "pair_ref": {"key": pair_key, "sha256": sha(pair_path)}})
        paths.append(path.relative_to(source))
    binary = tmp_path / "frozen-engine"
    binary.write_bytes(b"synthetic test executable; never launched")
    build = tmp_path / "build.json"
    atomic_json(build, {"binary_sha256": sha(binary), "backend": "synthetic-test", "source_fingerprint": "source-proof"})
    calls = []

    def pair_only(binary_path, payload, store, local):
        calls.append(deepcopy(payload))
        assert payload["kind"] == "pair_only" and payload["process_seed"] == 0
        assert store is None
        size = 2 * p.bins
        mass = np.full(size, 1 / size)
        rho = np.full(p.bins, 1 / p.bins)
        native = {"positions": np.linspace(-.9, .9, size), "rho": mass,
                  "edge": p.degree * np.outer(mass, mass).ravel(),
                  "projected_rho": rho, "projected_edge": p.degree * np.outer(rho, rho).ravel()}
        return {"frames": None, "initial_hash": "ab" * 32, "projection_l1": 0,
                "pair": {"axis": [-2 / 3, 0, 2 / 3],
                    "frames": [{"step": i, "time": i, "node_energy": .4, "edge_energy": .5, **native} for i in range(3)],
                    "diagnostics": {"max_node_mass_residual": 0, "max_fixed_degree_residual": 0,
                                    "opinion_method": "measure_moving", "executed_steps": 2}}}

    monkeypatch.setattr(overlay, "binary_result", pair_only)
    return source, paths, binary, build, calls, pair_only


def create(evidence, destination, **kwargs):
    source, paths, binary, build, _, _ = evidence
    return overlay.create_pair_overlay(source, paths, destination, binary=binary, pair_build_manifest=build, **kwargs)


def test_pair_only_overlay_shares_prediction_and_preserves_original_evidence(evidence, tmp_path):
    source, paths, _, _, calls, _ = evidence
    before = {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    source_records = [read_record(source / path) for path in paths]
    originals = {record["task"]["id"]: record for record in source_records}
    root = tmp_path / "overlay"
    manifest = create(evidence, root)
    assert len(manifest["records"]) == 2 and len(manifest["pairs"]) == len(calls) == 1
    assert manifest["pair_execution_kind"] == "pair_only" and not manifest["original_micro_evolution_rerun"]
    prediction = read_record(root / next(iter(manifest["pairs"].values()))["record"]["path"])
    assert "process_seed" not in prediction["task"] and "branch" not in prediction["task"]
    assert "initial" not in prediction["task"] and "micro_source_sha256" not in prediction["task"]
    seen = set()
    for view in overlay.iter_pair_overlay(root):
        identifier = view["micro"]["task"]["id"]
        assert identifier not in seen
        seen.add(identifier)
        old = originals[identifier]
        assert view["micro"]["task"] == old["task"]
        assert content_fingerprint(view["micro"]["result"]) == content_fingerprint(old["result"])
        assert view["micro_producer"]["producer_note"] == "original microscopic producer"
        assert view["prediction"]["task"]["parameters"]["opinion_method"] == "measure_moving"
        assert view["pair_producer"]["binding"] != view["micro_producer"]
        assert view["provenance"]["comparison_bins"] == old["task"]["parameters"]["bins"]
    assert seen == set(originals)
    assert before == {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()}


def test_portable_copy_reads_without_original_mount_and_authenticates_hashes(evidence, tmp_path, monkeypatch):
    root = tmp_path / "overlay"
    manifest = create(evidence, root)
    anchor = sha(root / "overlay.json")
    relocated = tmp_path / "relocated"
    shutil.copytree(root, relocated)
    evidence[0].rename(tmp_path / "source-offline")
    elsewhere = tmp_path / "different-cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    entry_id = next(iter(manifest["records"]))
    view = overlay.read_pair_overlay(relocated, entry_id, expected_manifest_sha256=anchor)
    assert view["prediction"]["result"]["initial_hash"] == view["micro"]["result"]["initial_hash"]
    copied = relocated / view["provenance"]["micro_record"]["path"]
    copied.write_bytes(copied.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="byte count|SHA256"):
        overlay.read_pair_overlay(relocated, entry_id, expected_manifest_sha256=anchor)


def test_wrong_complete_initial_state_is_rejected_without_relabeling(evidence, tmp_path, monkeypatch):
    source, _, _, _, calls, runner = evidence
    before = {path: sha(path) for path in source.rglob("*") if path.is_file()}

    def wrong(*args):
        result = runner(*args)
        result["initial_hash"] = "cd" * 32
        return result

    monkeypatch.setattr(overlay, "binary_result", wrong)
    root = tmp_path / "rejected"
    with pytest.raises(ProtocolError, match="complete Xi0 differs"):
        create(evidence, root)
    assert len(calls) == 1 and not (root / "overlay.json").exists()
    assert not list((root / "pairs").glob("*"))
    assert all(sha(path) == value for path, value in before.items())


@pytest.mark.parametrize("changes", [{"alpha": .2}, {"population": 48}, {"epsilon": .8}, {"bins": 5}, {"horizon": .4}, {"record_tau": .2}])
def test_physical_grid_and_time_changes_are_rejected_before_execution(evidence, tmp_path, changes):
    with pytest.raises(ProtocolError, match="only method/representation/quadrature"):
        create(evidence, tmp_path / "rejected", numerical_changes=changes)
    assert not evidence[4]


def test_new_numerical_configuration_and_binding_get_distinct_pair_identities(evidence, tmp_path):
    first = create(evidence, tmp_path / "first")
    second = create(evidence, tmp_path / "second", numerical_changes={"quadrature": 9})
    assert set(first["pairs"]) != set(second["pairs"])
    build = evidence[3]
    data = json.loads(build.read_text())
    atomic_json(build, {**data, "additional_producer_evidence": "separate declared producer"})
    third = create(evidence, tmp_path / "third")
    assert set(first["pairs"]) != set(third["pairs"])


def test_original_shared_pair_and_producer_are_also_authenticated(evidence, tmp_path):
    root = tmp_path / "overlay"
    manifest = create(evidence, root)
    entry_id = next(iter(manifest["records"]))
    old_pair = root / manifest["records"][entry_id]["original_shared_pair"]["path"]
    old_pair.write_bytes(old_pair.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="byte count|SHA256"):
        overlay.read_pair_overlay(root, entry_id)


def test_embedded_pair_sources_require_their_own_producer_evidence(evidence, tmp_path):
    source, paths = evidence[:2]
    raw = read_record(source / paths[0])
    reference = raw["result"].pop("pair_ref")
    old_pair = read_record(source / "micro" / "pairs" / (reference["key"] + ".msgpack.lz4"))
    raw["result"]["pair"] = old_pair["result"]["pair"]
    write_record(source / paths[0], raw["task"], raw["result"])
    with pytest.raises(ProtocolError, match="in-record producer binding"):
        create(evidence, tmp_path / "unbound")
    raw["task"]["binding"] = json.loads((source / "micro" / "binding.json").read_text())
    write_record(source / paths[0], raw["task"], raw["result"])
    manifest = create(evidence, tmp_path / "bound")
    assert len(manifest["records"]) == 2 and len(manifest["pairs"]) == 1
    assert len(list(overlay.iter_pair_overlay(tmp_path / "bound"))) == 2


def test_pair_only_must_not_return_micro_evolution(evidence, tmp_path, monkeypatch):
    runner = evidence[-1]

    def invalid(*args):
        result = runner(*args)
        result["frames"] = [{"step": 0}]
        return result

    monkeypatch.setattr(overlay, "binary_result", invalid)
    with pytest.raises(ProtocolError, match="microscopic evolution frames"):
        create(evidence, tmp_path / "rejected")


def test_unrelated_source_producer_document_is_rejected(evidence, tmp_path):
    producer = evidence[0] / "micro" / "binding.json"
    actual = json.loads(producer.read_text())
    atomic_json(producer, {**actual, "binary_sha256": "9" * 64})
    with pytest.raises(ProtocolError, match="producer binding differ"):
        create(evidence, tmp_path / "rejected")
    assert not evidence[4]


def test_reencoded_same_process_is_not_an_independent_micro_observation(evidence, tmp_path):
    source, paths = evidence[:2]
    record = read_record(source / paths[0])
    record["task"]["id"] = "reencoded-alias"
    record["task"]["roles"] = ["alias-label"]
    alias = Path("micro/raw/reencoded.msgpack.lz4")
    write_record(source / alias, record["task"], record["result"])
    assert sha(source / alias) != sha(source / paths[0])
    paths.append(alias)
    with pytest.raises(ProtocolError, match="duplicate microscopic process"):
        create(evidence, tmp_path / "rejected")
    assert len(evidence[4]) == 1


@pytest.mark.parametrize("fault", ["nonunit_dt", "repeated_step", "nonfinite_time"])
def test_invalid_source_clocks_are_rejected(evidence, tmp_path, fault):
    source, paths = evidence[:2]
    record = read_record(source / paths[0])
    if fault == "nonunit_dt":
        record["task"]["parameters"]["dt"] = .5
    elif fault == "repeated_step":
        record["result"]["frames"][1]["step"] = 0
    else:
        record["result"]["frames"][1]["time"] = float("nan")
    write_record(source / paths[0], record["task"], record["result"])
    with pytest.raises(ProtocolError, match="unit physical dt|observation clock"):
        create(evidence, tmp_path / "rejected")
    assert not evidence[4]


@pytest.mark.parametrize("fault", ["missing_initial_state", "negative_edge", "out_of_domain", "wrong_clock", "wrong_method"])
def test_prediction_snapshots_and_clock_are_checked(evidence, tmp_path, monkeypatch, fault):
    runner = evidence[-1]

    def invalid(*args):
        value = runner(*args)
        frame = value["pair"]["frames"][0]
        if fault == "missing_initial_state":
            frame.pop("rho")
        elif fault == "negative_edge":
            frame["edge"] = frame["edge"].copy()
            frame["edge"][0] = -.1
        elif fault == "out_of_domain":
            frame["positions"] = frame["positions"].copy()
            frame["positions"][0] = 2
        elif fault == "wrong_clock":
            value["pair"]["frames"][1]["time"] = 2
        else:
            value["pair"]["diagnostics"]["opinion_method"] = "measure"
        return value

    monkeypatch.setattr(overlay, "binary_result", invalid)
    with pytest.raises(ProtocolError):
        create(evidence, tmp_path / "rejected")


def _rewrite_pair_identity(root, manifest, change):
    """Keep content hashes coherent while creating a semantic contradiction."""
    old_key = next(iter(manifest["pairs"]))
    info = manifest["pairs"].pop(old_key)
    pair = read_record(root / info["record"]["path"])
    change(pair["task"])
    identity = {k: v for k, v in pair["task"].items() if k != "id"}
    new_key = fingerprint(identity)
    pair["task"]["id"] = new_key
    path = root / "pairs" / (new_key + ".msgpack.lz4")
    write_record(path, pair["task"], pair["result"])
    info["record"] = {"scope": "manifest", "path": path.relative_to(root).as_posix(), "sha256": sha(path), "bytes": path.stat().st_size}
    manifest["pairs"][new_key] = info
    records = {}
    for entry in manifest["records"].values():
        entry["pair_key"] = entry["identity"]["pair_key"] = new_key
        records[fingerprint(entry["identity"])] = entry
    manifest["records"] = records
    manifest["overlay_fingerprint"] = fingerprint({k: v for k, v in manifest.items() if k != "overlay_fingerprint"})
    atomic_json(root / "overlay.json", manifest)
    return next(iter(records))


@pytest.mark.parametrize("field", ["runtime_request", "initialization"])
def test_reader_crosschecks_declared_and_actual_population_request(evidence, tmp_path, field):
    root = tmp_path / "overlay"
    manifest = create(evidence, root)
    entry_id = _rewrite_pair_identity(root, manifest, lambda task: task[field].update(initial_rng="shared"))
    with pytest.raises(ProtocolError, match="frozen population request differ"):
        overlay.read_pair_overlay(root, entry_id)


def test_empty_manifest_is_not_a_successful_verification(evidence, tmp_path):
    root = tmp_path / "overlay"
    root.mkdir()
    atomic_json(root / "overlay.json", {"schema": "wrong", "records": {}, "pairs": {}})
    with pytest.raises(ProtocolError, match="schema/fingerprint"):
        list(overlay.iter_pair_overlay(root))


def test_iterator_anchors_one_manifest_for_every_process(evidence, tmp_path):
    root = tmp_path / "overlay"
    manifest = create(evidence, root)
    iterator = overlay.iter_pair_overlay(root)
    next(iterator)
    manifest["scope"] = "changed during iteration"
    manifest["overlay_fingerprint"] = fingerprint({k: v for k, v in manifest.items() if k != "overlay_fingerprint"})
    atomic_json(root / "overlay.json", manifest)
    with pytest.raises(ProtocolError, match="manifest content hash differs"):
        next(iterator)


@pytest.mark.parametrize("version", [
    "moving_moment_v1", "moving_moment_hull_v1", "moving_linear_hull_v1", "moving_moment_source_v1",
])
def test_cli_representation_controls_reach_solver_and_archived_identity(evidence, tmp_path, version):
    source, paths, binary, build, calls, _ = evidence
    output = tmp_path / "cli-overlay"
    overlay.main([
        "create", "--source-root", str(source), "--record", str(paths[0]),
        "--output", str(output), "--binary", str(binary), "--pair-build-manifest", str(build),
        "--moving-representation-version", version, "--moving-supports-per-bin", "2",
        "--moving-hk-closure", "finite_count_gaussian", "--moving-structure-mode", "histogram_l0",
    ])
    assert calls[0]["request"]["moving"] == {
        "representation_version": version, "supports_per_bin": 2,
        "hk_closure": "finite_count_gaussian", "structure_mode": "histogram_l0",
    }
    manifest = json.loads((output / "overlay.json").read_text())
    entry = next(iter(manifest["pairs"].values()))
    prediction = read_record(output / entry["record"]["path"])
    assert prediction["task"]["parameters"]["moving_representation_version"] == version
    assert len(list(overlay.iter_pair_overlay(output))) == 1


def test_cli_rejects_inactive_moving_controls_before_execution(evidence, tmp_path):
    source, paths, binary, build, calls, _ = evidence
    output = tmp_path / "invalid-overlay"
    with pytest.raises(SystemExit) as stopped:
        overlay.main([
            "create", "--source-root", str(source), "--record", str(paths[0]),
            "--output", str(output), "--binary", str(binary), "--pair-build-manifest", str(build),
            "--method", "measure", "--moving-representation-version", "moving_moment_source_v1",
        ])
    assert stopped.value.code == 2
    assert not calls and not output.exists()
