"""The illustrative task has its own identity and uses authentic directed state."""

import json
from copy import deepcopy

import numpy as np
import pytest

from common.experiments.plans import freeze_plan
from common.io.json import sha
from common.io.records import content_fingerprint
from common.io.tables import write_rows
from common.runtime.failures import ProtocolError
from experiments.paper_theory.evidence.design import design, topics
from experiments.paper_theory.evidence.network_snapshot import default_directory, from_bundle, read_export


def test_snapshot_design_is_independent_and_local_by_default(tmp_path):
    plan = design("network_snapshot")
    assert topics("network_snapshot") == ("network_snapshot",)
    assert len(plan["tasks"]) == 1
    task = plan["tasks"][0]
    assert task["roles"] == ["network_snapshot"]
    assert task["parameters"]["horizon"] == 120
    assert task["parameters"]["bins"] == 241
    assert task["parameters"]["opinion_method"] == "measure_moving"
    assert task["request_options"]["snapshot_taus"] == [0, 24, 120]
    assert default_directory(tmp_path) == tmp_path / "outputs/paper_theory/network_snapshot"
    assert task["id"] not in {t["id"] for t in design("main")["tasks"]}
    assert design("network_snapshot", 0.04)["analysis_protocol"]["main_snapshot_tau"] == 0.04
    with pytest.raises(ValueError, match="multiple"):
        design("network_snapshot", 0.03)


def test_network_render_input_is_portable_and_authenticates_both_csvs(tmp_path):
    write_rows(tmp_path / "network_nodes.csv", ["node", "opinion"], [(0, -0.2), (1, 0.4)])
    write_rows(tmp_path / "network_edges.csv.gz", ["source", "target"], [(1, 0)])
    manifest = {"files": {name: sha(tmp_path / name) for name in ("network_nodes.csv", "network_edges.csv.gz")}}
    (tmp_path / "network_manifest.json").write_text(json.dumps(manifest))
    nodes, edges, _ = read_export(tmp_path)
    assert nodes == [(0, -0.2), (1, 0.4)]
    assert edges == [(1, 0)]  # Direction and node identities survive the CSV boundary.
    (tmp_path / "network_nodes.csv").write_text("node,opinion\n0,1\n1,1\n")
    with pytest.raises(ProtocolError, match="changed"):
        read_export(tmp_path)


def _reuse_source(directory, *, pair_initial="shared-state"):
    from experiments.paper_theory.evidence.storage import DATABASE, ObservationStore, write_frames

    candidate = design("network_snapshot")
    micro = deepcopy(candidate["tasks"][0])
    micro["id"] = "fixture_micro"
    micro["parameters"] = {key: value for key, value in micro["parameters"].items()
                           if key != "opinion_method" and not key.startswith("moving_")}
    micro["parameters"]["horizon"] = 480
    micro["roles"] = ["matched"]
    pair = deepcopy(candidate["tasks"][0])
    pair.update(id="fixture_pair", kind="pair", execution="pair_only", process_seed=0, roles=["matched"])
    pair["parameters"]["horizon"] = 480
    plan = freeze_plan(directory / "plan.json", {**candidate, "tasks": [micro, pair]})
    projected_rho = np.zeros(241)
    projected_rho[[60, 180]] = .5
    projected_edge = np.diag(projected_rho * 15)
    frames = [{"step": round(tau / .02), "time": tau / .02,
               "exact_node_energy": energy, "exact_edge_energy": energy * 2,
               "node_energy": energy, "edge_energy": energy * 2,
               "rho": projected_rho, "edge": projected_edge}
              for tau, energy in [(0, 1.), (24, .6), (108, .2), (120, .1), (480, .01)]]
    predictions = [{**frame, "rho": np.array([.5, .5]), "edge": np.diag([7.5, 7.5]),
                    "positions": np.array([-.5, .5]), "projected_rho": projected_rho,
                    "projected_edge": projected_edge} for frame in frames]
    with ObservationStore(directory / DATABASE) as store:
        entries = {micro["id"]: {**write_frames(store, frames), "kind": "micro", "initial_hash": "shared-state"},
                   pair["id"]: {**write_frames(store, predictions), "kind": "pair", "initial_hash": pair_initial,
                                "diagnostics": {}, "trace_metadata": {},
                                "frames_fingerprint": content_fingerprint(predictions)}}
        docs = {ref["document"]: ref["sha256"] for entry in entries.values() for ref in store.references(entry)}
    (directory / "data_manifest.json").write_text(json.dumps({
        "schema": 3, "database": DATABASE, "plan_fingerprint": plan["plan_fingerprint"],
        "records": entries, "pairs": {}, "documents": docs,
        "provenance": [{"id": task["id"], "sha256": "original-producer"} for task in (micro, pair)],
        "bindings": {"source": "original-build"},
        "record_bindings": {task["id"]: {"binary_sha256": "original-build"} for task in (micro, pair)},
        "task_sources": {task["id"]: ["source"] for task in (micro, pair)},
        "source_bindings": {"source": {"micro": {"binary_sha256": "original-build"},
                                       "pair": {"binary_sha256": "original-build"}}},
    }))
    return plan


def test_reuse_restricts_observed_window_recomputes_reference_and_keeps_native_support(tmp_path):
    from experiments.paper_theory.evidence.bundle import Bundle
    from experiments.paper_theory.evidence.figures import Analysis

    source, output = tmp_path / "source", tmp_path / "figure1"
    original = _reuse_source(source)
    before = sha(source / "data_manifest.json")
    from_bundle(source, output, render=False)
    assert sha(source / "data_manifest.json") == before
    with Bundle(output) as bundle:
        assert bundle.plan["tasks"] == original["tasks"]
        assert bundle.manifest["bindings"] == {"source": "original-build"}
        assert bundle.manifest["task_sources"] == {task["id"]: ["source"] for task in original["tasks"]}
        comparisons = [task for task in bundle.analysis_tasks().values() if task.get("comparison")]
        assert len(comparisons) == 1
        assert comparisons[0]["micro_producer"] and comparisons[0]["pair_producer"]
        assert "pair" in bundle.record(comparisons[0])["result"]
        frames = bundle.prediction(bundle.tasks["fixture_pair"])["result"]["pair"]["frames"]
        np.testing.assert_array_equal(frames[1]["positions"], [-.5, .5])
    data = Analysis(output)
    try:
        response = data.rows("representative_response", .4)
        assert max(row["tau"] for row in response) == 120
        assert all(row["reference"] == pytest.approx(.15) for row in response if row["channel"] == "node")
        assert len(data.rows("representative_native_nodes", .4)) == 2
    finally:
        data.close()
    with pytest.raises(ValueError, match="no full-state graph"):
        read_export(output)


def test_reuse_rejects_different_actual_initial_states(tmp_path):
    source = tmp_path / "source"
    _reuse_source(source, pair_initial="different-state")
    with pytest.raises(ProtocolError, match="initial states differ"):
        from_bundle(source, tmp_path / "figure1", render=False)


def test_legacy_fixed_snapshot_plan_resumes_without_replacing_its_parameters(tmp_path):
    from experiments.paper_theory.study import plan

    candidate = design("network_snapshot")
    task = candidate["tasks"][0]
    task["parameters"] = {key: value for key, value in task["parameters"].items()
                          if key != "opinion_method" and not key.startswith("moving_")}
    task["parameters"]["bins"] = 161
    frozen = freeze_plan(tmp_path / "plan.json", candidate)
    assert plan(tmp_path, "network_snapshot", resume=True) == frozen
    assert frozen["tasks"][0]["parameters"]["bins"] == 161
