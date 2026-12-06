"""Data-selected TV contour levels from the steepest observed log-q changes.

The selection is discrete: at fixed alpha, compare adjacent q-grid means using
their true log10(q) spacing. The candidate TV level is the edge midpoint.
Separate same-level contour comparisons avoid equating two different TV values
when the algorithms select different candidates.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common.io.references import resolve_path
from common.plotting import setup_paper_params
from experiments.paper.main_scan import figure3, tv_boundaries


def read_grids(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    grids = {}
    for scope in ("pooled_p", "p0"):
        grids[scope] = {}
        for policy in figure3.POLICIES:
            mean, count = np.full((8, 8), np.nan), np.zeros((8, 8), int)
            for row in rows:
                if row["scope"] != scope or row["policy"] != policy:
                    continue
                i = list(figure3.GRID).index(float(row["q"]))
                j = list(figure3.GRID).index(float(row["alpha"]))
                mean[i, j] = float(row["mean_tv"]) if row["mean_tv"] else np.nan
                count[i, j] = int(row["n"])
            grids[scope][policy] = (mean, count)
    return grids


def slope_edges(grids, scope):
    result = []
    for policy, (mean, count) in grids.items():
        for j, alpha in enumerate(figure3.GRID):
            for i in range(7):
                low, high = mean[i, j], mean[i + 1, j]
                if not np.isfinite([low, high]).all():
                    continue
                slope = (high - low) / np.log10(figure3.GRID[i + 1] / figure3.GRID[i])
                result.append(
                    dict(
                        scope=scope,
                        policy=policy,
                        alpha=float(alpha),
                        q_low=float(figure3.GRID[i]),
                        q_high=float(figure3.GRID[i + 1]),
                        tv_low=float(low),
                        tv_high=float(high),
                        n_low=int(count[i, j]),
                        n_high=int(count[i + 1, j]),
                        slope=float(slope),
                        absolute_slope=float(abs(slope)),
                        threshold=float((low + high) / 2),
                    )
                )
    return result


def draw_contours(axis, grids, level, factor):
    for policy in figure3.POLICIES:
        for segment in tv_boundaries.log_contour_segments(grids[policy][0], level):
            x, y = 10 ** segment[:, 0], 10 ** segment[:, 1]
            axis.plot(x, y, color=tv_boundaries.COLORS[policy], lw=1.8)
            if policy == "StructureM9":
                axis.plot(x, y * factor, color=tv_boundaries.COLORS["OpinionM9"], ls="--", lw=1.5)
    ticks, labels = [0.005, 0.01, 0.03, 0.1, 0.3, 1], [".005", ".01", ".03", ".1", ".3", "1"]
    axis.set(
        xscale="log",
        yscale="log",
        xlim=(0.005, 1),
        ylim=(0.005, 1),
        xlabel=r"influence ($\alpha$)",
        ylabel=r"rewiring ($q$)",
    )
    axis.set_xticks(ticks, labels, rotation=45, ha="right")
    axis.set_yticks(ticks, labels)
    axis.minorticks_off()
    axis.set_box_aspect(1)
    axis.grid(color=".9", lw=0.5)


def render(grids, selected, factor, *, scope, criterion):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10.0))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.13, top=0.80, wspace=0.27, hspace=0.45)
    for j, policy in enumerate(figure3.POLICIES):
        case = selected[policy]
        axis = axes[0, j]
        mean, _ = grids[policy]
        col = list(figure3.GRID).index(case["alpha"])
        values = mean[:, col]
        color = tv_boundaries.COLORS[policy]
        axis.plot(figure3.GRID, values, "o-", color=color, lw=1.5, ms=4)
        axis.axvspan(case["q_low"], case["q_high"], color="#F5D48B", alpha=0.45)
        axis.plot([case["q_low"], case["q_high"]], [case["tv_low"], case["tv_high"]], color=color, lw=3)
        axis.axhline(case["threshold"], color="#687887", ls="--", lw=1)
        axis.set(xscale="log", xlim=(0.005, 1), xlabel=r"rewiring ($q$)", ylabel=r"mean $TV(I_p)$")
        ticks, labels = [0.005, 0.01, 0.03, 0.1, 0.3, 1], [".005", ".01", ".03", ".1", ".3", "1"]
        axis.set_xticks(ticks, labels)
        axis.minorticks_off()
        axis.grid(color=".9", lw=0.5)
        name = "Structure" if j == 0 else "Opinion"
        axis.set_title(rf"({chr(97 + j)}) {name}: $\alpha={case['alpha']:g}$", loc="left", fontsize=12)
        axis.text(
            0.04,
            0.96,
            rf"$c={case['threshold']:.4f}$; slope $={case['slope']:+.3f}$"
            + "\n"
            + rf"Endpoint sample counts: {case['n_low']}, {case['n_high']}",
            transform=axis.transAxes,
            va="top",
            fontsize=9,
        )
        ymin, ymax = np.nanmin(values), np.nanmax(values)
        axis.set_ylim(ymin - 0.12, ymax + 0.25)
        bottom = axes[1, j]
        draw_contours(bottom, grids, case["threshold"], factor)
        bottom.set_title(
            rf"({chr(99 + j)}) Level selected from {name}: {case['threshold']:.4f}", loc="left", fontsize=11
        )
    fig.text(0.09, 0.955, "TV levels at the steepest observed changes", fontsize=17, weight="bold")
    label = "Maximum absolute slope" if criterion == "absolute" else "Largest decrease"
    p_text = "repost probabilities pooled" if scope == "pooled_p" else "p=0"
    fig.text(
        0.09,
        0.915,
        f"{label} along log(q), at fixed alpha; all three batches; both k_h=0; {p_text}.",
        fontsize=10,
        color="#52606D",
    )
    handles = [
        Line2D([], [], color=tv_boundaries.COLORS["StructureM9"], lw=1.8, label="Structure observed"),
        Line2D([], [], color=tv_boundaries.COLORS["OpinionM9"], lw=1.8, label="Opinion observed"),
        Line2D(
            [],
            [],
            color=tv_boundaries.COLORS["OpinionM9"],
            ls="--",
            lw=1.5,
            label=rf"Initial-ratio prediction: $q_O={factor:.3f}q_S$",
        ),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.875), ncol=3, frameon=False, fontsize=9)
    fig.text(
        0.09,
        0.055,
        "Each lower panel compares both algorithms at the SAME selected TV level. All contour branches are retained.",
        fontsize=9,
        color="#52606D",
    )
    fig.text(
        0.09,
        0.022,
        "Candidate levels are midpoints of the steepest adjacent-q edges; they are descriptive grid selections, without confidence bands.",
        fontsize=8.5,
        color="#52606D",
    )
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contour-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    directory = resolve_path(args.contour_directory, base=Path.cwd())
    source = json.loads((directory / "tv_contour_sources.json").read_text())
    grids = read_grids(directory / "tv_contour_cells.csv")
    setup_paper_params()
    edges = []
    selections = []
    outputs = []
    for scope in ("pooled_p", "p0"):
        candidates = slope_edges(grids[scope], scope)
        edges.extend(candidates)
        criteria = ("absolute", "decrease") if scope == "pooled_p" else ("absolute",)
        for criterion in criteria:
            selected = {}
            for policy in figure3.POLICIES:
                own = [edge for edge in candidates if edge["policy"] == policy]
                choice = (
                    max(own, key=lambda edge: edge["absolute_slope"])
                    if criterion == "absolute"
                    else min(own, key=lambda edge: edge["slope"])
                )
                selected[policy] = choice
                selections.append(dict(criterion=criterion, **choice))
            fig = render(grids[scope], selected, source["initial_prediction_factor"], scope=scope, criterion=criterion)
            for ext in (".pdf", ".png"):
                path = directory / (f"tv_selected_thresholds_{scope}_{criterion}" + ext)
                kwargs = dict(dpi=170, pil_kwargs={"optimize": True}) if ext == ".png" else {}
                fig.savefig(path, facecolor="white", **kwargs)
                outputs.append(path)
                if path.stat().st_size >= 1024**2:
                    raise ValueError("figure exceeds 1 MiB")
            plt.close(fig)
    figure3.write_csv(directory / "tv_adjacent_q_slopes.csv", edges)
    figure3.write_csv(directory / "tv_selected_thresholds.csv", selections)
    receipt = dict(
        schema="ehk-steepest-tv-levels-v1",
        path_base="manifest-directory",
        input_cells_sha256=figure3.sha(directory / "tv_contour_cells.csv"),
        initial_prediction_factor=source["initial_prediction_factor"],
        selection="max abs finite difference in mean TV / delta log10(q) at fixed alpha; threshold is edge midpoint",
        secondary_criterion="most negative slope",
        same_level_comparisons=True,
        selections=selections,
        source_code_sha256=figure3.sha(Path(__file__)),
        outputs=figure3.output_manifest(outputs, base=directory),
    )
    (directory / "tv_selected_threshold_sources.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(selections, indent=2))


if __name__ == "__main__":
    main()
