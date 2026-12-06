"""Overlay TV contours at the separately selected levels of each algorithm.

This compares algorithm-specific characteristic locations. The shifted
Structure contour stays at the Structure-selected TV level; it is not a
prediction for the different Opinion-selected level.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common.io.references import portable_path, resolve_path
from common.plotting import setup_paper_params
from experiments.paper.main_scan import figure3, tv_boundaries, tv_thresholds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contour-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    directory = resolve_path(args.contour_directory, base=Path.cwd())
    cells = directory / "tv_contour_cells.csv"
    selections = directory / "tv_selected_thresholds.csv"
    grids = tv_thresholds.read_grids(cells)
    with selections.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    factor = json.loads((directory / "tv_contour_sources.json").read_text())["initial_prediction_factor"]
    setup_paper_params()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 6.15))
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.23, top=0.76, wspace=0.30)
    cases = [
        ("pooled_p", "absolute", "Pooled p: maximum absolute slope"),
        ("pooled_p", "decrease", "Pooled p: maximum decrease"),
        ("p0", "absolute", "p=0: maximum absolute slope"),
    ]
    vertices = []
    for index, (axis, (scope, criterion, title)) in enumerate(zip(axes, cases)):
        selected = {row["policy"]: row for row in rows if row["scope"] == scope and row["criterion"] == criterion}
        handles = []
        for policy in figure3.POLICIES:
            level = float(selected[policy]["threshold"])
            name = "Structure" if policy == "StructureM9" else "Opinion"
            color = tv_boundaries.COLORS[policy]
            for branch, segment in enumerate(tv_boundaries.log_contour_segments(grids[scope][policy][0], level)):
                x, y = 10 ** segment[:, 0], 10 ** segment[:, 1]
                axis.plot(x, y, color=color, lw=1.8)
                for point, (alpha, q) in enumerate(zip(x, y)):
                    vertices.append(
                        dict(
                            scope=scope,
                            criterion=criterion,
                            policy=policy,
                            level=level,
                            curve="observed",
                            branch=branch,
                            point=point,
                            alpha=alpha,
                            q=q,
                        )
                    )
                if policy == "StructureM9":
                    axis.plot(x, y * factor, color="#687887", ls="--", lw=1.5)
                    for point, (alpha, q) in enumerate(zip(x, y * factor)):
                        vertices.append(
                            dict(
                                scope=scope,
                                criterion=criterion,
                                policy=policy,
                                level=level,
                                curve="shifted Structure reference",
                                branch=branch,
                                point=point,
                                alpha=alpha,
                                q=q,
                            )
                        )
            handles.append(Line2D([], [], color=color, lw=1.8, label=rf"{name}: $c={level:.4f}$"))
        handles.append(Line2D([], [], color="#687887", ls="--", lw=1.5, label="Shifted Structure reference"))
        axis.set(
            xscale="log",
            yscale="log",
            xlim=(0.005, 1),
            ylim=(0.005, 1),
            xlabel=r"influence ($\alpha$)",
            ylabel=r"rewiring ($q$)",
        )
        ticks, labels = [0.005, 0.01, 0.03, 0.1, 0.3, 1], [".005", ".01", ".03", ".1", ".3", "1"]
        axis.set_xticks(ticks, labels, rotation=45, ha="right")
        axis.set_yticks(ticks, labels)
        axis.minorticks_off()
        axis.set_box_aspect(1)
        axis.grid(color=".9", lw=0.5)
        axis.tick_params(labelsize=10)
        axis.set_title(f"({chr(97 + index)}) {title}", loc="left", fontsize=11)
        axis.legend(
            handles=handles, loc="upper left", bbox_to_anchor=(0, 1.28), frameon=False, fontsize=9, borderaxespad=0
        )
    fig.text(0.065, 0.96, "Comparing boundaries at each algorithm's own TV level", fontsize=17, weight="bold")
    fig.text(
        0.065,
        0.905,
        "Both $k_h=0$; one terminal opinion peak; levels selected along log(q) at fixed alpha.",
        fontsize=10,
        color="#52606D",
    )
    fig.text(
        0.065,
        0.11,
        rf"Dashed reference: shift the Structure contour by $q_O={factor:.3f}q_S$, retaining its own TV level.",
        fontsize=10,
        color="#52606D",
    )
    fig.text(
        0.065,
        0.055,
        "The colored curves may use different TV values. This is a location comparison, not a same-TV prediction test.",
        fontsize=10,
        color="#52606D",
    )
    outputs = []
    for ext in (".pdf", ".png"):
        path = directory / ("tv_algorithm_specific_thresholds" + ext)
        kwargs = dict(dpi=175, pil_kwargs={"optimize": True}) if ext == ".png" else {}
        fig.savefig(path, facecolor="white", **kwargs)
        if path.stat().st_size >= 1024**2:
            raise ValueError("review figure exceeds the 1 MiB artifact limit")
        outputs.append(path)
    plt.close(fig)
    vertex_path = directory / "tv_algorithm_specific_threshold_vertices.csv"
    figure3.write_csv(vertex_path, vertices)
    outputs.append(vertex_path)
    receipt = dict(
        schema="ehk-algorithm-specific-tv-contours-v1",
        path_base="manifest-directory",
        input_sha256={portable_path(path, base=directory): figure3.sha(path) for path in (cells, selections)},
        initial_prediction_factor=factor,
        same_tv_levels=False,
        shifted_reference="Structure-selected TV level, not Opinion-selected TV level",
        selection_cases=[dict(scope=s, criterion=c) for s, c, _ in cases],
        source_code_sha256=figure3.sha(Path(__file__)),
        outputs=figure3.output_manifest(outputs, base=directory),
    )
    (directory / "tv_algorithm_specific_threshold_sources.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(outputs=[str(path) for path in outputs], vertices=len(vertices))))


if __name__ == "__main__":
    main()
