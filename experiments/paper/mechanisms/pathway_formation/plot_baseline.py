"""Figure 1: saved networks, state-index histories and their completed paths."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from numpy.typing import NDArray

from common.io.json import atomic_json, fingerprint, sha
from common.io.references import portable_path
from common.plotting import setup_paper_params
from common.storage.documents import DocumentStore, DocumentWrite
from ehk.analysis.statistics import analysis_protocol, source_identity
from ehk.domain import ScenarioMetadata
from ehk.metrics.evaluation import MeasurementEvaluator
from ehk.metrics.protocol import metric_protocol
from ehk.metrics.state import MeasurementRecord
from ehk.metrics.trajectory import pathway_index
from ehk.micro.observables import calc_active_step
from ehk.micro.simulation import SimulationAdapter
from experiments.paper.mechanisms.pathway_formation.figure1_design import SNAPSHOT_TIMES, figure1_tasks
from experiments.paper.paths import PATHWAY_FORMATION_OUTPUT
from experiments.workspaces import workspace_dir

if TYPE_CHECKING:
    from smp_bindings import RawSimulationRecord

# Frozen during the layout comparison. Keeping this chronology makes positions
# independent of the subset of snapshots ultimately selected for publication.
LAYOUT_TIMES = (0.0, 0.1, 0.15, 0.25, 0.5, 0.6, 1.0)
LAYOUT_SEED = 42
INITIAL_ITERATIONS = 50
FOLLOWING_ITERATIONS = 200
FIGURE_WIDTH = 0.95 * (8.5 - 4 / 2.54)  # 0.95 textwidth: article letter, 2 cm margins.
FIGURE_HEIGHT = 2.35
OUTPUT_STEM = "mech_map_baseline_cmp"
INDEX_COLORS = {"I_p": "#7452a4", "I_h": "#22816c", "I_s": "#d28b24"}
INDEX_MARKERS = {"I_p": "o", "I_h": "s", "I_s": "^"}
PATH_COLORS = ("#2868a4", "#b54d50")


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


def _paper_style() -> None:
    setup_paper_params()
    plt.rcParams.update(
        {
            "font.size": 7.1,
            "axes.labelsize": 7.1,
            "axes.titlesize": 7.5,
            "axes.linewidth": 0.55,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "legend.fontsize": 6.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": None,
            "savefig.facecolor": "white",
        }
    )


def _network(ax, snapshot: Snapshot, panel: str) -> None:
    positions = snapshot.positions
    ax.add_collection(
        LineCollection(
            positions[snapshot.edges], colors="#465365", linewidths=0.105, alpha=0.11, rasterized=True, zorder=1
        )
    )
    ax.scatter(
        positions[:, 0],
        positions[:, 1],
        s=1.75,
        c=snapshot.opinions,
        cmap="coolwarm",
        norm=Normalize(-1, 1),
        linewidths=0,
        rasterized=True,
        zorder=2,
    )
    ax.set(xlim=(-1.08, 1.08), ylim=(-1.08, 1.08), aspect="equal")
    ax.set_axis_off()
    ax.set_title(f"({panel}) $t_n={snapshot.normalized_time:g}$", loc="left", fontsize=7.2, pad=2)


def _indices(ax, case: CaseData, prefix: str, panel: str, *, top: bool) -> None:
    for key in INDEX_COLORS:
        ax.plot(
            case.steps / case.active_step,
            getattr(case, key),
            color=INDEX_COLORS[key],
            lw=0.82,
            zorder=2,
            label=f"${key}$",
        )
    for number, snapshot in enumerate(case.snapshots, 1):
        x = snapshot.step / case.active_step
        ax.axvline(x, color="#727983", lw=0.38, ls=(0, (2, 2)), alpha=0.48, zorder=0)
        for key in INDEX_COLORS:
            ax.plot(
                [x],
                [getattr(snapshot, key)],
                marker=INDEX_MARKERS[key],
                ms=2.65,
                mec=INDEX_COLORS[key],
                mfc="white",
                mew=0.6,
                linestyle="none",
                clip_on=False,
                zorder=4,
                gid=f"{prefix}{number}-{key}",
            )
        ax.text(
            x,
            1.055,
            str(number),
            transform=ax.get_xaxis_transform(),
            ha="right" if x < 0.015 else "center",
            va="bottom",
            fontsize=6.5,
            clip_on=False,
        )
    ax.set(xlim=(-0.015, 1.60), ylim=(-0.035, 1.045), ylabel="Index")
    ax.set_xticks([0, 0.5, 1, 1.5])
    ax.set_yticks([0, 0.5, 1])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.16, lw=0.45)
    ax.tick_params(pad=1.4)
    ax.yaxis.set_label_coords(-0.24, 0.5)
    ax.text(-0.25, 1.055, f"({panel})", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0)
    if top:
        # Preserve the aligned horizontal axis line, but no tick marks or title.
        ax.spines["bottom"].set_visible(True)
        ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
        ax.set_xlabel("")
    else:
        ax.set_xlabel("$t_n$", labelpad=1.1)
        ax.legend(
            loc="lower right",
            ncol=3,
            frameon=False,
            handlelength=1.05,
            handletextpad=0.3,
            columnspacing=0.65,
            borderpad=0.05,
            labelspacing=0.1,
        )


def _point_offset(prefix: str, normalized_time: float) -> tuple[int, int]:
    # Labels may move; the eight measured data points remain at their true coordinates.
    return {
        "a": {0.1: (-10, -10), 0.25: (-16, -10), 0.5: (-19, -10), 1.0: (-29, -7)},
        "c": {0.1: (5, -8), 0.25: (5, -8), 0.5: (-9, 11), 1.0: (4, 5)},
    }[prefix][normalized_time]


def _phase(ax, cases: tuple[CaseData, CaseData]) -> None:
    for case, prefix, label, color in zip(cases, ("a", "c"), ("PbS", "SbP"), PATH_COLORS):
        ax.plot(case.I_p, case.I_h, color=color, lw=1.0, label=f"{label}: $I_w={case.pathway_index:.3f}$")
        ax.plot([case.I_p[-1], 1], [case.I_h[-1], case.I_h[-1]], color=color, lw=0.8, ls=":")
        index = min(max(1, len(case.steps) // 3), len(case.steps) - 2)
        ax.annotate(
            "",
            xy=(case.I_p[index + 1], case.I_h[index + 1]),
            xytext=(case.I_p[index], case.I_h[index]),
            arrowprops={"arrowstyle": "->", "color": color, "lw": 0.9, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7},
        )
        for number, snapshot in enumerate(case.snapshots, 1):
            panel = f"{prefix}{number}"
            ax.plot(
                [snapshot.I_p],
                [snapshot.I_h],
                marker="o" if prefix == "a" else "D",
                ms=3.0,
                mfc="white",
                mec=color,
                mew=0.75,
                zorder=6,
                gid=panel,
            )
            ax.annotate(
                panel,
                (snapshot.I_p, snapshot.I_h),
                xytext=_point_offset(prefix, snapshot.normalized_time),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=6.5,
                color=color,
                annotation_clip=False,
                arrowprops={
                    "arrowstyle": "-",
                    "color": color,
                    "lw": 0.38,
                    "alpha": 0.72,
                    "shrinkA": 1.5,
                    "shrinkB": 2.2,
                },
                zorder=7,
            )
    ax.set(xlim=(-0.045, 1.19), ylim=(-0.04, 1.21), xlabel="$I_p$", ylabel="$I_h$")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.tick_params(pad=1.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.15, lw=0.45)
    ax.xaxis.labelpad = ax.yaxis.labelpad = 1
    ax.text(-0.22, 1.025, "(e)", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0)
    ax.legend(
        loc="lower right",
        frameon=False,
        fontsize=6.0,
        handlelength=1.1,
        handletextpad=0.4,
        labelspacing=0.22,
        borderpad=0.03,
    )


def render_figure(cases: tuple[CaseData, CaseData]) -> Figure:
    """Render the sole adopted layout, at its final 0.95-textwidth size."""
    if len(cases) != 2 or any(len(case.snapshots) != 4 for case in cases):
        raise ValueError("Figure 1 requires two cases with four snapshots each")
    _paper_style()
    figure = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
    for row, (case, prefix) in enumerate(zip(cases, ("a", "c"))):
        bottom = 0.565 if row == 0 else 0.105
        for column, snapshot in enumerate(case.snapshots):
            panel = f"{prefix}{column + 1}"
            ax = figure.add_axes([0.005 + column * 0.515 / 4, bottom, 0.515 / 4 * 0.985, 0.35], label=panel)
            _network(ax, snapshot, panel)
    bax = figure.add_axes([0.605, 0.565, 0.168, 0.335], label="b")
    dax = figure.add_axes([0.605, 0.105, 0.168, 0.335], sharex=bax, label="d")
    _indices(bax, cases[0], "a", "b", top=True)
    _indices(dax, cases[1], "c", "d", top=False)
    _phase(figure.add_axes([0.822, 0.105, 0.171, 0.795], label="e"), cases)
    cax = figure.add_axes([0.535, 0.165, 0.008, 0.66], label="opinion-colorbar")
    colorbar = figure.colorbar(
        ScalarMappable(norm=Normalize(-1, 1), cmap="coolwarm"), cax=cax, orientation="vertical", ticks=[-1, 0, 1]
    )
    colorbar.ax.tick_params(labelsize=6.0, length=1.7, width=0.4, pad=1)
    colorbar.ax.set_title("$x$", fontsize=7.0, pad=2.5)
    colorbar.outline.set_linewidth(0.4)
    return figure


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, help="Raw run root; defaults to the local_mech workspace.")
    parser.add_argument(
        "--output", type=Path, help="Figure directory; defaults to EHK_PATHWAY_FORMATION_OUTPUT_DIR/figures."
    )
    args = parser.parse_args(argv)
    root = args.workspace.expanduser().resolve() if args.workspace is not None else workspace_dir("local_mech")
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else PATHWAY_FORMATION_OUTPUT.resolve() / "figures"
    )
    from smp_bindings import RawSimulationRecord

    tasks = figure1_tasks()
    # The adapter is used only to authenticate completion and persisted metadata.
    adapter = SimulationAdapter(Path(), root)
    cases, sources = [], []
    for task in tasks:
        if not adapter.is_cached(task):
            raise ValueError(f"missing or unfinished Figure 1 run: {root / task.id}; run figure1_design first")
        before = source_identity(root / task.id)
        with RawSimulationRecord(str(root), task.metadata) as record:
            case = load_case(record)
        if source_identity(root / task.id) != before:
            raise RuntimeError(f"raw inputs changed while drawing Figure 1: {task.id}")
        cases.append(case)
        sources.append(before)
    pair = (cases[0], cases[1])
    output.mkdir(parents=True, exist_ok=True)
    implementation = {
        "experiments/paper/mechanisms/pathway_formation/plot_baseline.py": sha(__file__),
        "experiments/paper/mechanisms/pathway_formation/figure1_design.py": sha(
            Path(__file__).with_name("figure1_design.py")
        ),
        "src/common/plotting/core.py": sha(Path(__file__).resolve().parents[4] / "src/common/plotting/core.py"),
    }
    protocol = analysis_protocol()
    key = fingerprint(
        {"sources": [source.fingerprint for source in sources], "analysis": protocol, "figure": implementation}
    )
    database = output.parent / "derived" / "analysis.sqlite"
    sources = [replace(source, directory=portable_path(source.directory, base=database.parent)) for source in sources]
    case_keys = {case.name: fingerprint((key, case.name)) for case in pair}
    with DocumentStore(database) as store:
        store.put_many(
            [
                DocumentWrite(
                    "figure1.protocol",
                    key,
                    {"sources": sources, "analysis": protocol, "figure": implementation, "case_keys": case_keys},
                ),
                *[DocumentWrite("figure1.cases", case_keys[case.name], case) for case in pair],
            ]
        )
    figure = render_figure(pair)
    try:
        figure.savefig(output / f"{OUTPUT_STEM}.png", dpi=320)
        figure.savefig(output / f"{OUTPUT_STEM}.pdf", dpi=400)
    finally:
        plt.close(figure)
    provenance = {
        "figure": "EHK Figure 1",
        "path_schema": 2,
        "database": portable_path(database, base=output),
        "analysis_key": key,
        "implementation_sha256": implementation,
        "metric_protocol": metric_protocol(),
        "layout": {
            "method": "force",
            "seed": LAYOUT_SEED,
            "initial_iterations": INITIAL_ITERATIONS,
            "following_iterations": FOLLOWING_ITERATIONS,
            "chronology": LAYOUT_TIMES,
            "sorted_nodes_edges": True,
            "coordinate_limits": [-1.08, 1.08],
        },
        "snapshot_times": SNAPSHOT_TIMES,
        "normalized_time": "t_n=t/t_a; floor(t_n*t_a) selects the saved state",
        "activity": "first sampled I_s crossing max(.98*I_s(T),.75), interpolated to integer t_a by calc_active_step",
        "b_axis": "bottom spine visible; no ticks, tick labels or x-axis title",
        "size_inches": [FIGURE_WIDTH, FIGURE_HEIGHT],
        "network": "all nodes and directed ties; arrowheads omitted",
        "versions": {package: version(package) for package in ("numpy", "scipy", "networkx", "matplotlib")},
        "cases": [
            {
                "metadata": case.metadata,
                "source": source,
                "document_key": case_keys[case.name],
                "t_a": case.active_step,
                "T": case.terminal_step,
                "I_w": case.pathway_index,
                "snapshot_steps": [snap.step for snap in case.snapshots],
            }
            for case, source in zip(pair, sources)
        ],
        "outputs": {f"{OUTPUT_STEM}.{suffix}": sha(output / f"{OUTPUT_STEM}.{suffix}") for suffix in ("png", "pdf")},
    }
    atomic_json(output / "provenance.json", provenance)
    print(output / f"{OUTPUT_STEM}.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
