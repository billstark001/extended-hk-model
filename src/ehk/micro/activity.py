"""Native-step activities measured from saved opinion and rewiring histories.

The saved-record boundary reads opinions, event rows and graph snapshots only.
Nothing in this module simulates, sanitizes a record or reads plotting artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from smp_bindings.record import RawSimulationRecord


def _integer(value, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _vector(values, name: str) -> NDArray:
    result = np.array(values, dtype=float, copy=True)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite one-dimensional array")
    if (result < 0).any():
        raise ValueError(f"{name} must be nonnegative")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class ActivityData:
    """Per-agent rates for updates ``t -> t+1``, with ``t=0,...,T-1``."""

    R: NDArray
    V: NDArray
    blocked_attempts: int = 0
    checked_graph_steps: tuple[int, ...] = ()

    def __post_init__(self):
        rates = _vector(self.R, "R")
        displacement = _vector(self.V, "V")
        if len(rates) != len(displacement):
            raise ValueError("R and V must describe the same updates")
        blocked = _integer(self.blocked_attempts, "blocked_attempts")
        steps = tuple(_integer(step, "checked graph step") for step in self.checked_graph_steps)
        if any(step > len(rates) for step in steps) or any(a >= b for a, b in zip(steps, steps[1:])):
            raise ValueError("checked graph steps must increase within the saved history")
        object.__setattr__(self, "R", rates)
        object.__setattr__(self, "V", displacement)
        object.__setattr__(self, "blocked_attempts", blocked)
        object.__setattr__(self, "checked_graph_steps", steps)


def _successors(graph, agents: int) -> list[set[int]]:
    if not graph.is_directed() or graph.is_multigraph():
        raise ValueError("activity replay requires a simple directed graph")
    for node in graph:
        if _integer(node, "graph node") >= agents:
            raise ValueError("graph node is outside the opinion population")
    return [set(graph.successors(agent)) if agent in graph else set() for agent in range(agents)]


def load_activity(record: RawSimulationRecord) -> ActivityData:
    """Measure full native history, counting completed replacements by event replay.

    Logged step ``s`` is the completed transition ``s-1 -> s``. A logged target
    that already exists is blocked, not a completed replacement. Every saved
    graph is checked against replay, and each user's out-degree is preserved.
    The caller owns and opens the record/event connection; only SELECT is used.
    """
    opinions = np.asarray(record.opinions[:], dtype=float)
    if opinions.ndim != 2 or opinions.shape[0] < 1 or opinions.shape[1] < 1 or not np.isfinite(opinions).all():
        raise ValueError("saved opinions must be a finite (T+1, agents) history")
    terminal, agents = opinions.shape[0] - 1, opinions.shape[1]
    if _integer(getattr(record, "max_step", terminal), "max_step") != terminal:
        raise ValueError("saved opinion length differs from max_step")
    if _integer(getattr(record, "agents", agents), "agents", minimum=1) != agents:
        raise ValueError("saved opinion width differs from the recorded population")
    steps = tuple(sorted(_integer(step, "saved graph step") for step in record.graph_paths))
    if not steps or steps[0] != 0 or steps[-1] > terminal:
        raise ValueError("saved graph steps must include zero and lie within the opinion history")
    successors = _successors(record._get_stored_graph(0), agents)
    degrees = np.array([len(neighbors) for neighbors in successors], dtype=int)
    counts = np.zeros(terminal, dtype=int)
    blocked = 0
    checked = [0]
    if record.events_db is None:
        raise ValueError("activity replay requires a loaded read-only event connection")
    cursor = record.events_db.execute(
        "SELECT e.step,e.id,e.agent_id,r.unfollow,r.follow FROM events e "
        "LEFT JOIN rewiring_events r ON r.event_id=e.id "
        "WHERE e.type='Rewiring' ORDER BY e.step,e.id"
    )
    try:
        pending = cursor.fetchone()
        if pending is not None and _integer(pending[0], "event step") < 1:
            raise ValueError("rewiring events must use completed steps beginning at one")
        for completed in range(1, terminal + 1):
            while pending is not None and pending[0] == completed:
                _, event_id, agent, unfollow, follow = pending
                agent = _integer(agent, "rewiring agent")
                unfollow = _integer(unfollow, "unfollow target")
                follow = _integer(follow, "follow target")
                if max(agent, unfollow, follow) >= agents:
                    raise ValueError(f"rewiring event {event_id} has an invalid agent")
                if follow in successors[agent]:
                    blocked += 1
                else:
                    if unfollow not in successors[agent]:
                        raise ValueError(f"rewiring event {event_id} removes a missing edge")
                    successors[agent].remove(unfollow)
                    successors[agent].add(follow)
                    counts[completed - 1] += 1
                pending = cursor.fetchone()
            if completed in record.graph_paths:
                saved = _successors(record._get_stored_graph(completed), agents)
                if any(actual != expected for actual, expected in zip(successors, saved)):
                    raise ValueError(f"rewiring replay differs from saved graph at step {completed}")
                checked.append(completed)
        if pending is not None:
            raise ValueError("rewiring events extend outside the saved opinion history")
        if not np.array_equal(degrees, [len(neighbors) for neighbors in successors]):
            raise ValueError("rewiring replay changed a user's out-degree")
    finally:
        cursor.close()
    displacement = np.abs(np.diff(opinions, axis=0)).mean(axis=1)
    return ActivityData(counts / agents, displacement, blocked, tuple(checked))
