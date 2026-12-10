"""Native R/V measurements count only completed, graph-verified replacements."""

import sqlite3
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from ehk.micro.activity import load_activity


@pytest.fixture
def native_activity_record():
    graph = nx.DiGraph([(0, 1), (0, 2), (1, 0), (2, 1)])
    final = graph.copy()
    final.remove_edge(1, 0)
    final.add_edge(1, 2)
    graphs = {0: graph, 2: final}
    database = sqlite3.connect(":memory:")
    database.execute("CREATE TABLE events (step INTEGER, id INTEGER, agent_id INTEGER, type TEXT)")
    database.execute("CREATE TABLE rewiring_events (event_id INTEGER, unfollow INTEGER, follow INTEGER)")
    database.executemany("INSERT INTO events VALUES (?, ?, ?, 'Rewiring')", [(1, 1, 0), (2, 2, 1)])
    database.executemany("INSERT INTO rewiring_events VALUES (?, ?, ?)", [(1, 1, 2), (2, 0, 2)])
    database.commit()
    database.execute("PRAGMA query_only=ON")
    record = SimpleNamespace(
        opinions=np.array([[-0.5, 0.0, 0.5], [-0.4, 0.1, 0.4], [-0.4, 0.2, 0.3]]),
        max_step=2,
        agents=3,
        graph_paths={0: "initial", 2: "final"},
        _get_stored_graph=graphs.__getitem__,
        events_db=database,
    )
    try:
        yield record, graphs
    finally:
        database.close()


def test_load_activity_excludes_blocked_attempts_and_checks_saved_graphs(native_activity_record):
    record, graphs = native_activity_record
    original_edges = {step: set(graph.edges) for step, graph in graphs.items()}
    writes_before = record.events_db.total_changes
    activity = load_activity(record)

    np.testing.assert_allclose(activity.R, [0, 1 / 3])
    np.testing.assert_allclose(activity.V, [0.1, 1 / 15])
    assert activity.blocked_attempts == 1
    assert activity.checked_graph_steps == (0, 2)
    assert record.events_db.total_changes == writes_before
    assert {step: set(graph.edges) for step, graph in graphs.items()} == original_edges


def test_load_activity_rejects_replay_that_differs_from_a_saved_graph(native_activity_record):
    record, graphs = native_activity_record
    graphs[2].remove_edge(2, 1)
    graphs[2].add_edge(2, 0)

    with pytest.raises(ValueError, match="saved graph at step 2"):
        load_activity(record)
