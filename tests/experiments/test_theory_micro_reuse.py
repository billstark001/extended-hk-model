"""A saved histogram cannot masquerade as recoverable simulator state."""

from copy import deepcopy

import lz4.frame
import msgpack
import pytest

from common.experiments.plans import freeze_plan
from common.io.json import atomic_json, fingerprint, sha
from common.io.records import write_record
from common.runtime.failures import ProtocolError
from experiments.paper_theory.evidence.bundle import export_raw
from experiments.paper_theory.evidence.micro_reuse import audit, main
from theory.parameters import Parameters


def create_source(root, *, natural=False, checkpoint=False):
    p = Parameters(alpha=.02, ratio=2, epsilon=.4, degree=2, recommendations=1,
                   population=24, bins=3, quadrature=3, dt=1, horizon=120, record_tau=.1).to_dict()
    task = {
        "id": "micro_fixture", "kind": "micro", "parameters": p, "request_options": {},
        "initial": 0, "branch": 0, "initial_seed": 17000, "process_seed": 24000,
        "selection": "weighted", "roles": ["population"],
    }
    if natural:
        task.update(execution="micro_only", micro_stopping={"mode": "ehk_natural"})
    frames = [{"time": float(step), "step": step, "exact_node_energy": .1,
               "exact_edge_energy": .1, "exact_variance": .01, "exact_discordant": 0}
              for step in (0, 6000)]
    frames[-1].update(rho=[1 / 3] * 3, edge=[2 / 9] * 9, microscopic_opinions=[0.] * 24)
    result = {"initial_hash": "full-initial-hash", "frames": frames}
    if natural:
        result["stopping"] = {"mode": "ehk_natural", "executed_steps": 6000, "max_steps": 6000,
                              "stop_reason": "horizon", "stable_steps": 0}
    else:
        # No file is created for this reference: the pure-micro audit must not
        # read an otherwise valid historical record's shared prediction.
        result["pair_ref"] = {"key": "a" * 64, "sha256": "b" * 64}
    if checkpoint:
        cp = root / "micro/checkpoints/micro_fixture/checkpoint-000006000.msgpack.lz4"
        cp.parent.mkdir(parents=True)
        metadata = {
            "DynamicsType": "HK", "NodeCount": 24, "NodeFollowCount": 2,
            "RecsysFactoryType": "Random", "RecsysCount": 1, "PostRetainCount": 1,
            "HKParams": {"Tolerance": .4, "Influence": .02, "RewiringRate": .04, "RepostRate": 0},
            "RecSysParams": {"Steepness": 1, "Tolerance": .4, "NoiseStd": 0, "OpRandomNoiseStd": 0},
        }
        state = {"Graph": {"nodes": [], "edges": []}, "Opinions": [0.] * 24,
                 "Posts": {}, "RecsysDumpData": b"", "RNGStates": {"selection": b"state"}, "CurStep": 6001}
        with lz4.frame.open(cp, "wb") as stream:
            stream.write(msgpack.packb({"Metadata": metadata, "Data": msgpack.packb(state),
                                       "CompletedStep": 6000, "StableSteps": 0}))
        result["checkpoint"] = {"path": str(cp), "sha256": sha(cp), "completed_step": 6000,
                                "stable_steps": 0, "initial_hash": result["initial_hash"], "process_seed": 24000}
    plan = freeze_plan(root / "plan.json", {"schema": 1, "profile": "fixture", "tasks": [task]})
    path = root / "micro/raw/micro_fixture.msgpack.lz4"
    write_record(path, task, result)
    return plan, task, result, path


def target_plan(task):
    task = deepcopy(task)
    task.update(id="micro_target", execution="micro_only", micro_stopping={"mode": "ehk_natural"})
    task["parameters"]["horizon"] = 400
    return {"tasks": [task]}


def test_old_6000_observation_requires_replay_and_never_resolves_pair(tmp_path):
    source = tmp_path / "old"
    _, task, _, path = create_source(source)
    before = sha(path)
    report = audit([source, source], target_plan=target_plan(task))
    assert report["counts"] == {"replay_required": 1}
    assert report["target_counts"] == {"replay_required": 1}
    record = report["records"][0]
    assert record["observed_t"] == 6000 and record["observed_tau"] == 120
    assert record["checkpoint"]["status"] == "absent"
    assert sha(path) == before


def test_checkpoint_candidate_is_not_automatically_a_completed_20000_result(tmp_path):
    source = tmp_path / "checkpoint-source"
    _, task, _, _ = create_source(source, natural=True, checkpoint=True)
    report = audit([source], target_plan=target_plan(task))
    assert report["target_counts"] == {"candidate_for_runtime_validation": 1}
    cp = report["records"][0]["checkpoint"]
    assert cp["completed_step"] == 6000 and cp["stable_steps"] == 0
    assert "branch=false" in cp["reason"]
    different = target_plan(task)
    different["tasks"][0]["process_seed"] += 1
    assert audit([source], target_plan=different)["target_counts"] == {"new_process": 1}


def test_checkpoint_hash_corruption_cannot_offer_continuation(tmp_path):
    source = tmp_path / "corrupt"
    _, task, result, path = create_source(source, natural=True, checkpoint=True)
    result["checkpoint"]["sha256"] = "a" * 64
    write_record(path, task, result)
    report = audit([source], target_plan=target_plan(task))
    assert report["target_counts"] == {"replay_required": 1}
    assert report["records"][0]["checkpoint"]["status"] == "invalid"


def test_fixed_horizon_checkpoint_does_not_prove_no_earlier_natural_halt(tmp_path):
    source = tmp_path / "fixed-checkpoint"
    _, task, _, _ = create_source(source, checkpoint=True)
    report = audit([source], target_plan=target_plan(task))
    assert report["records"][0]["checkpoint"]["status"] == "candidate_for_runtime_validation"
    assert report["target_counts"] == {"replay_required": 1}


def test_natural_halt_can_be_complete_but_quiet_scalar_curve_is_insufficient(tmp_path):
    source = tmp_path / "halted"
    _, task, result, path = create_source(source, natural=True)
    result["stopping"].update(stop_reason="halt", stable_steps=61)
    write_record(path, task, result)
    assert audit([source], target_plan=target_plan(task))["target_counts"] == {"completed_observation": 1}
    result["stopping"]["stable_steps"] = 60
    write_record(path, task, result)
    assert audit([source], target_plan=target_plan(task))["target_counts"] == {"replay_required": 1}


def test_migration_hash_is_authenticated_and_output_cannot_be_source_child(tmp_path):
    source = tmp_path / "migrated"
    plan, task, _, path = create_source(source)
    atomic_json(source / "migration_manifest.json", {
        "identity": {"plan_fingerprint": plan["plan_fingerprint"]},
        "records": {task["id"]: {"path": path.relative_to(source).as_posix(), "sha256": "a" * 64}},
    })
    with pytest.raises(ProtocolError, match="migration raw content/path"):
        audit([source])
    with pytest.raises(SystemExit):
        main(["--source", str(source), "--output-dir", str(source / "audit")])
    assert not (source / "audit").exists()


def test_portable_micro_bundle_is_audited_without_raw_or_pair_dependency(tmp_path):
    source, bundle = tmp_path / "raw", tmp_path / "portable"
    _, task, _, _ = create_source(source, natural=True)
    export_raw(source, bundle, kinds=("micro",), resolve_pairs=False)
    source.rename(tmp_path / "offline-source")
    report = audit([bundle], target_plan=target_plan(task))
    assert report["target_counts"] == {"replay_required": 1}
    assert report["records"][0]["authentication"] == "authenticated observation documents"


def test_portable_natural_terminal_evidence_survives_without_raw(tmp_path):
    source, bundle = tmp_path / "halted-raw", tmp_path / "halted-portable"
    _, task, result, path = create_source(source, natural=True)
    result["stopping"].update(stop_reason="halt", stable_steps=61)
    write_record(path, task, result)
    export_raw(source, bundle, kinds=("micro",), resolve_pairs=False)
    source.rename(tmp_path / "halted-offline")
    assert audit([bundle], target_plan=target_plan(task))["target_counts"] == {"completed_observation": 1}
