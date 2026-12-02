"""Render Figure 2 schematics offline from model-owned, editable configuration.

The historical HTML used unseeded random graphs. This renderer preserves its
five schematic states and Bezier diagram, with explicit deterministic graph and
layout seeds. The graphs are illustrations, never simulation observations.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, PathPatch
from matplotlib.path import Path as DrawingPath

from common.io.json import atomic_json, sha
from common.plotting import setup_paper_params
from common.plotting.files import save_figure


def _save(fig, output, stem):
    for suffix in ("pdf", "svg", "png"):
        save_figure(fig, output / f"{stem}.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def _control(point, tangent):
    angle = np.deg2rad(tangent["angle"])
    # The HTML uses 480 x 350 plot pixels and inverts screen y.
    return point + tangent["length"] * np.array([np.cos(angle) / 480, np.sin(angle) / 350])


def pathway_diagram(config, output):
    points = {key: np.array([value["x"], value["y"]]) / 100 for key, value in config["points"].items()}
    paths = {}
    for connection, tangent in config["tangents"].items():
        start, end = (points[key] for key in connection)
        paths[connection] = [start, _control(start, tangent["out"]), _control(end, tangent["in"]), end]
    fig, ax = plt.subplots(figsize=(6.4, 4.7))
    for connections, color in ((("12", "24", "45"), "#df6d6d"), (("13", "35"), "#6d9fdf")):
        vertices = [np.array([points["1"][0], 0]), points["1"]]
        codes = [DrawingPath.MOVETO, DrawingPath.LINETO]
        for connection in connections:
            vertices.extend(paths[connection][1:])
            codes.extend([DrawingPath.CURVE4] * 3)
        vertices.extend([np.array([points["5"][0], 0]), vertices[0]])
        codes.extend([DrawingPath.LINETO, DrawingPath.CLOSEPOLY])
        ax.add_patch(PathPatch(DrawingPath(vertices, codes), facecolor=color, edgecolor="none", alpha=0.22))
    for connection in ("12", "13", "24", "34", "35", "25"):
        ax.add_patch(
            FancyArrowPatch(
                path=DrawingPath(
                    paths[connection], [DrawingPath.MOVETO, DrawingPath.CURVE4, DrawingPath.CURVE4, DrawingPath.CURVE4]
                ),
                arrowstyle="-|>",
                mutation_scale=12,
                color=".2",
                lw=1.2,
                linestyle="--" if connection in ("34", "25") else "-",
            )
        )
    for key, (x, y) in points.items():
        ax.plot([x, x], [0, 1], ":", color=".65", lw=0.6, zorder=0)
        ax.plot([0, 1], [y, y], ":", color=".65", lw=0.6, zorder=0)
        ax.plot(x, y, "o", color="#8b4513", ms=5)
        ax.annotate(key, (x, y), xytext=(-8, 9), textcoords="offset points", weight="bold")
    ax.set(
        xlim=(0, 1.07),
        ylim=(0, 1.03),
        xlabel=r"$I_p$",
        ylabel=r"$I_h$",
        xticks=[points[key][0] for key in ("1", "4", "5")],
        xticklabels=["random", "consensual", "segregated"],
        yticks=[points[key][1] for key in ("1", "5")],
        yticklabels=["rand.", "max."],
    )
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, output, "f_grad_index_illust")


def _network(state, config, seed):
    rng = np.random.default_rng(seed)
    n, m = config["nodes"], config["edges"]
    name = state["name"]
    values = rng.uniform(-1, 1, n)
    if name == "homogenized":
        values = np.linspace(-state["color_gap"], state["color_gap"], n)
    elif name in ("polarized", "segregated"):
        values = np.where(np.arange(n) < n // 2, -state["color_gap"], state["color_gap"])
    elif name == "consensual":
        values = np.where(rng.random(n) > 0.85, rng.uniform(-0.4, 0.4, n), 0)
    all_pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    within = all_pairs
    cross = []
    if name == "homogenized":
        within = [(i, j) for i, j in all_pairs if abs(i - j) < n / 6]
    elif name in ("polarized", "segregated"):
        within = [(i, j) for i, j in all_pairs if (i < n // 2) == (j < n // 2)]
        cross = [(i, j) for i, j in all_pairs if (i < n // 2) != (j < n // 2)]
    graph = nx.DiGraph()
    graph.add_nodes_from(range(n))
    cross_count = state.get("interlinks", 0)
    graph.add_edges_from(within[index] for index in rng.choice(len(within), m - cross_count, replace=False))
    if cross_count:
        graph.add_edges_from(cross[index] for index in rng.choice(len(cross), cross_count, replace=False))
    positions = nx.spring_layout(graph, seed=seed, iterations=180)
    return graph, positions, values


def example_networks(config, output):
    networks = config["networks"]
    fig = plt.figure(figsize=(9.4, 5.8))
    grid = fig.add_gridspec(2, 3, wspace=0.33, hspace=0.28)
    axes = [
        fig.add_subplot(grid[:, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, 1]),
        fig.add_subplot(grid[0, 2]),
        fig.add_subplot(grid[1, 2]),
    ]
    for index, (ax, state) in enumerate(zip(axes, networks["states"], strict=True)):
        graph, positions, values = _network(state, networks, networks["seed"] + index)
        nx.draw_networkx_edges(
            graph, positions, ax=ax, arrows=True, arrowsize=5, width=0.45, alpha=0.4, node_size=24, edge_color=".4"
        )
        nx.draw_networkx_nodes(
            graph,
            positions,
            ax=ax,
            node_size=24,
            node_color=values,
            cmap=plt.get_cmap("coolwarm"),
            vmin=-1,
            vmax=1,
            linewidths=0,
        )
        ax.set_title(state["title"], fontsize=10)
        ax.set_aspect("equal")
        ax.set_axis_off()
    for start, end, dashed in ((0, 1, False), (0, 2, False), (1, 3, False), (2, 4, False), (1, 4, True), (2, 3, True)):
        fig.add_artist(
            ConnectionPatch(
                xyA=(1.02, 0.5),
                coordsA=axes[start].transAxes,
                xyB=(-0.03, 0.5),
                coordsB=axes[end].transAxes,
                arrowstyle="-|>",
                mutation_scale=11,
                lw=1,
                color=".3",
                linestyle="--" if dashed else "-",
            )
        )
    _save(fig, output, "f_example_networks")


def render(config_path, output):
    config_path, output = Path(config_path), Path(output)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    setup_paper_params()
    pathway_diagram(config, output)
    example_networks(config, output)
    atomic_json(
        output / "illustration_manifest.json",
        dict(
            config_sha256=sha(config_path),
            renderer_sha256=sha(__file__),
            description="Schematic states, not simulation observations; historical HTML random seed was unrecorded.",
            network_seed=config["networks"]["seed"],
            files={
                path.name: sha(path) for path in sorted(output.iterdir()) if path.suffix in (".pdf", ".png", ".svg")
            },
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("layout.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    render(args.config, args.output)


if __name__ == "__main__":
    main()
