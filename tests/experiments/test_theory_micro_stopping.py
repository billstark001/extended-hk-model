"""Natural endpoints are complete only with the explicit microscopic contract."""

from copy import deepcopy

import numpy as np
import pytest

from common.experiments.plans import freeze_plan
from common.io.json import atomic_json
from common.io.records import write_record
from experiments.paper_theory.evidence.bundle import Bundle, export_raw
from experiments.paper_theory.evidence.design import design
from experiments.paper_theory.evidence.selection import ExperimentSelection
from theory.runtime.completed import cached, micro_endpoint
from theory.runtime.population import population_request


def fixture():
    task = design("population_micro", selection=ExperimentSelection(where={
        "epsilon": (.4,), "population": (250,), "dynamics": ("hk",),
        "recommender": ("random",), "initial": (0,), "branch": (0,),
    }))["tasks"][0]
    bins, count = task["parameters"]["bins"], task["parameters"]["population"]
    rho = np.zeros(bins)
    rho[bins // 2] = 1
    frames = [{
        "step": step, "time": float(step), "exact_node_energy": 0., "exact_edge_energy": 0.,
        "exact_variance": 0., "exact_discordant": 0., "rho": rho,
        "edge": 15 * np.outer(rho, rho).ravel(), "microscopic_opinions": np.zeros(count),
    } for step in (0, 1, 60, 61)]
    result = {"initial_hash": "frozen-initial", "projection_l1": 0., "frames": frames,
              "stopping": {"mode": "ehk_natural", "max_steps": 20000, "executed_steps": 61,
                           "stable_steps": 61, "stop_reason": "halt"}}
    return task, result


def test_transport_preserves_explicit_micro_stop_and_cap():
    task, _ = fixture()
    request = population_request(task, inspection={})
    assert request["micro_stopping"] == {"mode": "ehk_natural"}
    assert request["request"]["steps"] == 20000
    with pytest.raises(ValueError, match="micro_only"):
        population_request({**task, "execution": None}, inspection={})
    changed = deepcopy(task)
    changed["parameters"]["horizon"] = 400.02
    with pytest.raises(ValueError, match="20000"):
        population_request(changed, inspection={})


def test_early_natural_record_survives_cache_and_offline_export(tmp_path):
    task, result = fixture()
    raw, output = tmp_path / "raw", tmp_path / "portable"
    freeze_plan(raw / "plan.json", {"schema": 1, "profile": "population_micro", "tasks": [task]})
    path = raw / "micro/raw" / (task["id"] + ".msgpack.lz4")
    result["checkpoint"] = {"path": "missing-on-offline-machine", "sha256": "identity"}
    write_record(path, task, result)
    atomic_json(raw / "micro/binding.json", {"binary_sha256": "test", "request_schema_sha256": "test"})
    assert cached(path, task, "micro")
    assert micro_endpoint(task, result) == 61
    export_raw(raw, output, resolve_pairs=False)
    with Bundle(output) as bundle:
        decoded = bundle.record(task)["result"]
        assert decoded["stopping"] == result["stopping"]
        assert decoded["checkpoint"] == result["checkpoint"]
        assert decoded["frames"][-1]["step"] == 61
        assert len(decoded["frames"]) == len(result["frames"])
        for actual, expected in zip(decoded["frames"], result["frames"]):
            for name in ("exact_variance", "exact_node_energy", "exact_edge_energy"):
                assert actual[name] == expected[name]
            # Joint-edge fields preserve the independent-pairing reference
            # needed by the excess-concordance diagnostic.
            np.testing.assert_array_equal(actual["edge"], expected["edge"])


@pytest.mark.parametrize("change", [
    lambda r: r.pop("stopping"),
    lambda r: r["stopping"].update(stable_steps=60),
    lambda r: r["stopping"].update(stop_reason="horizon"),
    lambda r: r["stopping"].update(max_steps=6000),
    lambda r: r["frames"][-1].pop("edge"),
    lambda r: r["frames"][-1].pop("microscopic_opinions"),
])
def test_old_prefix_or_unproven_stop_is_not_a_completed_new_task(tmp_path, change):
    task, result = fixture()
    change(result)
    path = tmp_path / "trace.msgpack.lz4"
    write_record(path, task, result)
    assert not cached(path, task, "micro")


def test_horizon_stop_requires_the_full_cap_and_fixed_legacy_keeps_its_endpoint():
    task, result = fixture()
    result["stopping"].update(stop_reason="horizon", stable_steps=0, executed_steps=20000)
    result["frames"][-1].update(step=20000, time=20000.)
    assert micro_endpoint(task, result) == 20000
    legacy = deepcopy(task)
    legacy.pop("micro_stopping")
    legacy["parameters"]["horizon"] = 120
    assert micro_endpoint(legacy, result) == 6000
