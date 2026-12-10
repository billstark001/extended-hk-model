"""Measured histories and frozen network-layout inputs for Figure 1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from ehk.domain import ScenarioMetadata
from ehk.metrics.evaluation import MeasurementEvaluator
from ehk.metrics.state import MeasurementRecord
from ehk.metrics.trajectory import pathway_index
from ehk.micro.observables import calc_active_step
from experiments.paper.mechanisms.pathway_formation.figure1_design import SNAPSHOT_TIMES

if TYPE_CHECKING:
    from smp_bindings import RawSimulationRecord


# Frozen during the layout comparison. Keeping this chronology makes positions
# independent of the subset of snapshots ultimately selected for publication.
LAYOUT_TIMES = (0.0, 0.1, 0.15, 0.25, 0.5, 0.6, 1.0)
LAYOUT_SEED = 42
INITIAL_ITERATIONS = 50
FOLLOWING_ITERATIONS = 200


@dataclass(frozen=True)
class Snapshot:
    normalized_time: float
    step: int
    opinions: NDArray
    edges: NDArray
    positions: NDArray
    I_p: float
    I_h: float
    I_s: float


@dataclass(frozen=True)
class CaseData:
    name: str
    metadata: ScenarioMetadata
    active_step: int
    terminal_step: int
    steps: NDArray
    I_p: NDArray
    I_h: NDArray
    I_s: NDArray
    pathway_index: float
    snapshots: tuple[Snapshot, ...]


def _readonly(values) -> NDArray:
    result = np.array(values, copy=True)
    result.setflags(write=False)
    return result


def load_case(record: RawSimulationRecord) -> CaseData:
    """Measure the raw history and select four states relative to activity time.

    I_w and t_a use the canonical adaptive history. Direct evaluations of the
    frozen layout times are inserted into the displayed curves without changing
    either summary. Graph sorting affects the drawing only, never measurement.
    """
    measured = MeasurementRecord.from_saved_record(record)
    if measured.max_step <= 0:
        raise ValueError("Figure 1 requires a nonempty saved trajectory")
    evaluator = MeasurementEvaluator()
    steps, homophily, polarization, subjective = evaluator.indices(measured)
    if not all(np.all(np.isfinite(values)) for values in (homophily, polarization, subjective)):
        raise ValueError("Figure 1 requires finite state-index histories")
    active = int(calc_active_step(steps, subjective, 0.98, 0.75)[1])
    if active <= 0:
        raise ValueError("Figure 1 time normalization requires a positive activity time")
    tendency = pathway_index(polarization, homophily)
    indices = {
        int(step): (float(ip), float(ih), float(isub))
        for step, ip, ih, isub in zip(steps, polarization, homophily, subjective)
    }
    layout_steps = sorted({int(time * active) for time in LAYOUT_TIMES})
    states = {}
    previous = None
    for step in layout_steps:
        opinions = np.asarray(record.opinions[step])
        original = record.get_graph(step)
        if set(original.nodes) != set(range(len(opinions))):
            raise ValueError("network nodes must index the complete saved opinion vector")
        graph = nx.DiGraph()
        graph.add_nodes_from(sorted(original.nodes))
        graph.add_edges_from(sorted(original.edges))
        previous = nx.spring_layout(
            graph,
            pos=previous,
            seed=LAYOUT_SEED,
            method="force",
            iterations=INITIAL_ITERATIONS if previous is None else FOLLOWING_ITERATIONS,
            threshold=1e-4,
            scale=1,
            center=(0, 0),
        )
        positions = np.asarray([previous[node] for node in range(len(opinions))])
        ip, isub, ih = evaluator.point(measured, step)
        indices[step] = (float(ip), float(ih), float(isub))
        states[step] = (
            _readonly(opinions),
            _readonly(np.asarray(list(graph.edges), dtype=int).reshape(-1, 2)),
            _readonly(positions),
        )
    snapshots = []
    for time in SNAPSHOT_TIMES:
        step = int(time * active)
        opinions, edges, positions = states[step]
        ip, ih, isub = indices[step]
        snapshots.append(Snapshot(time, step, opinions, edges, positions, ip, ih, isub))
    display_steps = np.array(sorted(indices), dtype=int)
    display = np.array([indices[int(step)] for step in display_steps])
    return CaseData(
        name=record.metadata.UniqueName,
        metadata=record.metadata,
        active_step=active,
        terminal_step=int(record.max_step),
        steps=_readonly(display_steps),
        I_p=_readonly(display[:, 0]),
        I_h=_readonly(display[:, 1]),
        I_s=_readonly(display[:, 2]),
        pathway_index=tendency,
        snapshots=tuple(snapshots),
    )
