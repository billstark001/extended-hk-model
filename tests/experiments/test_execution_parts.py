"""Independent execution owns one trace while historical coupled runs remain readable."""

from copy import deepcopy

import pytest

from common.experiments.execution import execute_tasks
from common.io.records import read_record, write_record
from common.runtime.failures import ProtocolError
from theory.parameters import Parameters
from theory.runtime import task_adapters as adapters
from theory.runtime.completed import cached
from theory.runtime.population import population_request
from theory.runtime.records import read_micro


def task(kind):
    return dict(
        id=kind + "-fixture",
        kind=kind,
        execution="pair_only" if kind == "pair" else "micro_only",
        parameters=Parameters(alpha=0.5, horizon=1.0, bins=3, quadrature=3).to_dict(),
        request_options={"final_state": False, "snapshot_taus": [0, 0.5, 1]},
        roles=["matched"],
        initial=0,
        branch=0,
        initial_seed=17,
        process_seed=23,
        selection="weighted",
    )


def frames(*, exact=False):
    prefix = "exact_" if exact else ""
    return [
        dict(time=float(i), step=i, **{prefix + "node_energy": 1 / (i + 1), prefix + "edge_energy": 0.5 / (i + 1)})
        for i in range(3)
    ]


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    binary = tmp_path / "binary"
    binary.write_bytes(b"fixture executable; never launched")
    calls = []

    def execute(binary, payload, store, local):
        calls.append((payload["kind"], payload["id"]))
        pair = dict(
            frames=frames(),
            diagnostics=dict(max_node_mass_residual=0.0, max_fixed_degree_residual=0.0),
        )
        return dict(
            initial_hash="ab" * 32,
            projection_l1=0.0,
            frames=None if payload["kind"] == "pair_only" else frames(exact=True),
            pair=pair,
        )

    monkeypatch.setattr(adapters, "binary_result", execute)
    return binary, calls


def test_micro_only_executes_no_prediction_and_resumes(tmp_path, runtime):
    binary, calls = runtime
    specification = task("micro")
    directory = tmp_path / "micro" / "raw"
    execute_tasks([specification], adapters.PopulationAdapter(directory, binary))
    path = directory / (specification["id"] + ".msgpack.lz4")
    record = read_micro(path)
    assert set(record["result"]) == {"initial_hash", "projection_l1", "frames"}
    assert not (directory.parent / "pairs").exists()
    assert calls == [("micro_only", specification["id"])]
    assert cached(path, specification, "micro")
    before = path.read_bytes()
    execute_tasks([specification], adapters.PopulationAdapter(directory, binary))
    assert calls == [("micro_only", specification["id"])]
    assert path.read_bytes() == before
    changed = {**specification, "process_seed": 24}
    with pytest.raises(ProtocolError, match="protocol differs"):
        cached(path, changed, "micro")


@pytest.mark.parametrize("fault", ["endpoint", "energy", "order", "coupled"])
def test_incomplete_independent_micro_is_not_reused(tmp_path, runtime, fault):
    binary, _ = runtime
    specification = task("micro")
    adapter = adapters.PopulationAdapter(tmp_path / "micro" / "raw", binary)
    result = adapter.compute_result(specification)
    if fault == "endpoint":
        result["frames"].pop()
    elif fault == "energy":
        del result["frames"][1]["exact_edge_energy"]
    elif fault == "order":
        result["frames"][1]["time"] = 0.0
    else:
        result["pair_ref"] = {"key": "ab" * 32, "sha256": "cd" * 32}
    path = adapter.directory / (specification["id"] + ".msgpack.lz4")
    write_record(path, specification, result)
    assert not cached(path, specification, "micro")


def test_pair_only_executes_no_micro_and_resumes_without_final_state(tmp_path, runtime):
    binary, calls = runtime
    specification = task("pair")
    directory = tmp_path / "pair" / "raw"
    execute_tasks([specification], adapters.PredictionAdapter(directory, binary))
    path = directory / (specification["id"] + ".msgpack.lz4")
    record = read_record(path)
    assert record["task"] == specification
    assert set(record["result"]) == {"initial_hash", "projection_l1", "pair"}
    assert calls == [("pair_only", specification["id"])]
    assert cached(path, specification, "pair")
    execute_tasks([specification], adapters.PredictionAdapter(directory, binary))
    assert calls == [("pair_only", specification["id"])]
    record["result"]["pair"]["frames"].pop()
    write_record(path, specification, record["result"])
    assert not cached(path, specification, "pair")


def test_pair_only_rejects_microscopic_evolution(tmp_path, runtime, monkeypatch):
    binary, _ = runtime

    def invalid(*args):
        return dict(initial_hash="ab" * 32, projection_l1=0.0, frames=frames(exact=True), pair={})

    monkeypatch.setattr(adapters, "binary_result", invalid)
    adapter = adapters.PredictionAdapter(tmp_path / "pair" / "raw", binary)
    with pytest.raises(ProtocolError, match="microscopic evolution"):
        adapter.compute_result(task("pair"))


@pytest.mark.parametrize("kind", ["micro", "pair"])
def test_population_parts_reject_nonunit_opportunity_steps(kind):
    specification = task(kind)
    specification["parameters"]["dt"] = 0.5
    with pytest.raises(ValueError, match="require dt=1 opportunity time"):
        population_request(specification)


def test_historical_coupled_task_still_resolves_its_verified_pair(tmp_path, runtime):
    binary, calls = runtime
    specification = task("micro")
    del specification["execution"]
    directory = tmp_path / "micro" / "raw"
    execute_tasks([specification], adapters.PopulationAdapter(directory, binary))
    path = directory / (specification["id"] + ".msgpack.lz4")
    stored = read_record(path)
    assert "pair_ref" in stored["result"] and "pair" not in stored["result"]
    assert [kind for kind, _ in calls] == ["pair_only", "micro_only"]
    resolved = read_micro(path)
    assert len(resolved["result"]["pair"]["frames"]) == 3
    reference = deepcopy(stored["result"]["pair_ref"])
    pair_path = directory.parent / "pairs" / (reference["key"] + ".msgpack.lz4")
    pair_path.write_bytes(b"changed prediction")
    assert not cached(path, specification, "micro")


def test_micro_source_can_be_read_when_its_old_shared_pair_is_unavailable(tmp_path, runtime):
    binary, _ = runtime
    specification = task("micro")
    del specification["execution"]
    directory = tmp_path / "micro" / "raw"
    execute_tasks([specification], adapters.PopulationAdapter(directory, binary))
    path = directory / (specification["id"] + ".msgpack.lz4")
    before = path.read_bytes()
    reference = read_record(path)["result"]["pair_ref"]
    pair_path = directory.parent / "pairs" / (reference["key"] + ".msgpack.lz4")
    pair_path.unlink()
    micro = read_micro(path, resolve_pair=False)
    assert micro["result"]["pair_ref"] == reference
    assert len(micro["result"]["frames"]) == 3 and "pair" not in micro["result"]
    assert path.read_bytes() == before
    with pytest.raises(FileNotFoundError):
        read_micro(path)
