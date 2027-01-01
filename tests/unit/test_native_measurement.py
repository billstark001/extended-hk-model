"""Native adapter regressions retained from the paper's input/channel audits."""

import hashlib
import json
import sqlite3
from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest

from ehk.micro import measurement


@pytest.fixture
def runtime(monkeypatch):
    defaults = dict(group_options=dict(bandwidth=0.02, confirm=3), bridge_options=dict(detail_output=False))
    native = Mock()
    native.defaults.side_effect = lambda epsilon: deepcopy(defaults)
    native.execute.side_effect = lambda operation: operation("owned client")
    monkeypatch.setattr(measurement, "runtime", native)
    return native


@pytest.fixture
def snapshot():
    return dict(
        opinions=[-0.3, 0.3, 0.0],
        edges=[(0, 2)],
        posts=None,
        cores=[dict(id=17, members=[0]), dict(id=42, members=[1])],
    )


@pytest.mark.parametrize(
    "changed",
    [
        dict(edges=[(0.9, 2)]),
        dict(edges=[(0, 2), (0, 2)]),
        dict(edges=[(2, 2)]),
        dict(cores=[]),
        dict(cores=[dict(id=0, members=[0]), dict(id=0, members=[1])]),
        dict(cores=[dict(id=0, members=[0]), dict(id=1, members=[0])]),
        dict(pairs=[]),
        dict(cores=None, pairs=[(0, 1)]),
        dict(pairs=[(17, 99)]),
        dict(posts=[None]),
        dict(posts=[None, None, dict(opinion=0.1, step=3)], step=2),
        dict(branch_sides=1),
        dict(guard=0.45),
        dict(step=1.5),
    ],
)
def test_invalid_snapshot_rejected_before_native_dispatch(runtime, snapshot, changed):
    with pytest.raises(ValueError):
        measurement.measure_snapshot(**dict(snapshot, **changed))
    runtime.defaults.assert_not_called()
    runtime.request.assert_not_called()


@pytest.mark.parametrize("value", [True, False, np.bool_(True), np.bool_(False), np.array(True)])
def test_boolean_values_are_not_numeric_inputs(value):
    for operation in (
        lambda: measurement.exact_integer(value, "ID"),
        lambda: measurement.normalize_opinions([value]),
        lambda: measurement.normalize_posts([dict(author=0, opinion=value)], 1),
        lambda: measurement.group_options(value),
    ):
        with pytest.raises(ValueError):
            operation()
    assert measurement.exact_integer(np.int64(2), "ID") == 2
    assert measurement.normalize_opinions([np.float32(0.5)]) == [0.5]


def test_unknown_post_slots_preserve_shape_and_exact_ids():
    assert measurement.normalize_posts([dict(author=None, step=None, opinion=0.1), None], 2) == [
        dict(author=-1, step=-1, opinion=0.1),
        None,
    ]
    for post in (dict(author=1.5, opinion=0.1), dict(author=0, opinion=float("nan"))):
        with pytest.raises(ValueError):
            measurement.normalize_posts([post], 1)


@pytest.mark.parametrize("config", [dict(kind="two_means"), dict(unknown_option=1), dict(h_factor=0)])
def test_unsupported_detection_config_is_rejected(runtime, config):
    with pytest.raises(ValueError):
        measurement.group_options(0.45, config)
    runtime.request.assert_not_called()


def test_snapshot_preserves_explicit_cohort_and_post_identity(runtime, snapshot):
    measurement.measure_snapshot(
        **dict(snapshot, pairs=[(42, 17)], branch_sides=True, posts=[dict(author=2, step=7, opinion=0.2), None, None])
    )
    request = runtime.request.call_args.args[0]
    assert request["bridge_cores"] == [[0], [1]]
    assert request["bridges"]["fixed_pairs"] == [[2, 1]]
    assert request["bridges"]["branch_sides"] is True
    assert request["groups"]["confirm"] == 1
    assert request["states"][0]["step"] == 7
    assert request["states"][0]["posts"] == {0: [dict(AgentID=2, Step=7, Opinion=0.2)]}
    assert request["states"][0]["graph"]["adjacency"][0] == {2: {}}


def test_detection_uses_native_kde_and_keeps_config_annotation(runtime):
    runtime.request.return_value = {"results": [{"groups": {"detection": {"cores": []}}}]}
    config = dict(name="wide", h_factor=2.0)
    detected = measurement.detect_cores([-0.3, 0.3], config=config)
    request = runtime.request.call_args.args[0]
    assert request["groups"]["bandwidth"] == 0.04
    assert request["measurements"] == ["groups"]
    assert detected == dict(cores=[], name="wide", kind="kde", config=config, definition_version=2)


def test_saved_run_requires_an_explicit_collection(runtime):
    with pytest.raises(TypeError, match="collection"):
        measurement.analyze_simulation("saved-run")
    for selection in (None, {}, {"profile": ""}, measurement.CollectionSpec(profile="")):
        with pytest.raises(ValueError, match="collection"):
            measurement.analyze_simulation("saved-run", collection=selection)
    runtime.defaults.assert_not_called()
    runtime.execute.assert_not_called()


def test_saved_run_explicit_collection_and_output_selection(runtime, monkeypatch, tmp_path):
    analyze = Mock(return_value={"output": {"directory": str(tmp_path)}})
    monkeypatch.setattr(measurement, "analyze_run", analyze)
    measurement.analyze_simulation("saved-run", collection=measurement.CollectionSpec(profile="plot"))
    first = analyze.call_args.kwargs
    assert first["collection"].to_wire() == {"profile": "plot"}
    assert first["output"] is None
    assert first["client"] == "owned client"
    collection = dict(profile="lifecycle", channels=["P"])
    measurement.analyze_simulation(
        "saved-run",
        end=12,
        branch_sides=True,
        collection=collection,
        output_directory=tmp_path,
        archive_native=True,
        output_metadata={"study": "selected"},
    )
    second = analyze.call_args.kwargs
    assert second["collection"] == collection
    assert second["end"] == 12
    assert second["bridges"]["branch_sides"] is True
    assert second["output"].to_wire() == dict(
        directory=str(tmp_path.resolve()), archive_native=True, metadata={"study": "selected"}
    )


@pytest.mark.parametrize(
    "changed",
    [
        dict(end=1.5),
        dict(output_stride=True),
        dict(branch_sides=1),
        dict(archive_native=1),
        dict(archive_native=True),
        dict(output_metadata={"study": "missing directory"}),
    ],
)
def test_invalid_collection_rejected_before_native_dispatch(runtime, changed):
    with pytest.raises(ValueError):
        measurement.analyze_simulation("saved-run", collection={"profile": "plot"}, **changed)
    runtime.defaults.assert_not_called()
    runtime.execute.assert_not_called()


def response():
    return dict(
        analysis=dict(
            definition_version=2,
            branch_ledger_version=1,
            bridge_options={},
            bridge_events=[dict(type="conversion", scope="union")],
            bridge_episodes=[],
            summaries=[],
            branch_events=[dict(channel="opinion", type="formation", side=None)],
            branch_episodes=[],
            branch_summaries=[],
        )
    )


def test_channel_views_keep_unsupported_missing_and_measured_zero_distinct():
    data = response()
    assert measurement.channel_ledger(data, "P")["events"] == []
    assert measurement.channel_ledger(data, "O")["events"][0]["type"] == "formation"
    data["analysis"]["events_included"] = False
    assert measurement.channel_ledger(data, "O")["events"] is None
    assert measurement.channel_ledger(data, "O")["supported"] is True
    del data["analysis"]["branch_ledger_version"]
    assert measurement.channel_ledger(data, "O")["supported"] is False
    assert measurement.channel_ledger(data, "O")["summaries"] is None
    assert measurement.channel_ledger(data, "U")["supported"] is True
    data["analysis"].pop("bridge_options")
    for channel in ("U", "O", "P", "S"):
        ledger = measurement.channel_ledger(data, channel)
        assert ledger["supported"] is False
        assert all(ledger[key] is None for key in ("events", "episodes", "summaries"))


def test_pair_side_is_explicit_and_cannot_be_requested_for_union():
    data = response()
    assert measurement.channel_ledger(data, "O", side=0)["supported"] is False
    data["analysis"]["bridge_options"]["branch_sides"] = True
    side = dict(channel="opinion", type="formation", scope="pair", side=0, group_ids=[1, 2])
    data["analysis"]["branch_events"].append(side)
    assert measurement.channel_ledger(data, "O", side=0)["events"] == [side]
    assert len(measurement.channel_ledger(data, "O")["events"]) == 1
    with pytest.raises(ValueError):
        measurement.channel_ledger(data, "U", side=0)


def test_collection_ledger_keeps_unselected_products_unavailable(monkeypatch):
    store = Mock()
    store.selection = dict(channels=["O"], scopes=["union"], products=["summaries"])
    store.metadata = dict(analysis=dict(bridge_options={}), branch_ledger_version=1)
    store.has_product.side_effect = lambda product: product in store.selection["products"]
    store.rows.return_value = iter([{"epoch": 1}])
    reader = Mock()
    reader.return_value.__enter__ = Mock(return_value=store)
    reader.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr("ehk.bridges.store.Reader", reader)
    data = dict(output=dict(directory="selected-collection"))
    ledger = measurement.channel_ledger(data, "O")
    assert ledger["supported"] is True
    assert ledger["events"] is ledger["episodes"] is None
    assert ledger["summaries"] == [{"epoch": 1}]
    store.rows.assert_called_once_with("summaries", channel="O", side=None)
    assert measurement.channel_ledger(data, "P")["supported"] is False


def test_collection_without_native_bridge_ledger_reports_unavailable(tmp_path):
    """A real Reader's branch-version-0 capabilities override declared selection."""
    directory = tmp_path / "groups-only"
    directory.mkdir()
    database = directory / "results.sqlite"
    with sqlite3.connect(database) as connection:
        connection.executescript(
            "PRAGMA user_version=1;"
            "CREATE TABLE run_info(id INTEGER PRIMARY KEY,population,source_max_step,"
            "definition_version,branch_ledger_version,completed);"
            "INSERT INTO run_info VALUES(1,3,10,2,0,1);"
            "CREATE TABLE symbols(id INTEGER PRIMARY KEY,value TEXT);"
            "CREATE TABLE domains(id INTEGER PRIMARY KEY,scope,g0,g1,epoch);"
        )
    metadata = dict(
        schema_version=1,
        completed=True,
        definition_version=2,
        branch_ledger_version=0,
        population=3,
        source_max_step=10,
        resolved_selection=dict(
            channels=["U", "O", "P", "S"],
            scopes=["union", "pair"],
            products=["summaries", "series", "events", "episodes"],
        ),
        analysis=dict(bridge_options=dict(branch_sides=True)),
        files={
            "results.sqlite": dict(
                bytes=database.stat().st_size, sha256=hashlib.sha256(database.read_bytes()).hexdigest()
            )
        },
    )
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    for channel, side in (("U", None), ("O", None), ("P", None), ("S", None), ("P", 0)):
        ledger = measurement.channel_ledger(dict(output=dict(directory=directory)), channel, side=side)
        assert ledger["supported"] is False
        assert ledger["events_available"] is ledger["episodes_available"] is False
        assert all(ledger[table] is None for table in ("events", "episodes", "summaries"))
