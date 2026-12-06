"""Observed TV(Ip) level sets versus the initial-activity displacement prediction.

This is a separate diagnostic for the quantity in Figure 3d--f. Contours are
interpolated in log(alpha),log(q), retaining all branches rather than forcing
nonmonotone TV into a single first-passage curve. No uncertainty bands or
new pathway classification are inferred from these descriptive level sets.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from common.io.references import resolve_path
from common.plotting import setup_paper_params
from experiments.paper.main_scan import figure3

COLORS = {"StructureM9": "#246EA6", "OpinionM9": "#D47727"}


def mean_tv_grid(rows, policy, *, repost=None):
    mean, count = np.full((8, 8), np.nan), np.zeros((8, 8), dtype=int)
    for i, q in enumerate(figure3.GRID):
        for j, alpha in enumerate(figure3.GRID):
            values = [
                row.p_backdrop
                for row in rows
                if row.recsys_type == policy
                and row.post_retain_count == 0
                and row.last_opinion_peak_count == 1
                and row.decay == alpha
                and row.rewiring == q
                and (repost is None or row.repost_rate == repost)
                and row.pathway_integral is not None
                and math.isfinite(row.pathway_integral)
                and row.p_backdrop is not None
                and math.isfinite(row.p_backdrop)
            ]
            count[i, j] = len(values)
            if values:
                mean[i, j] = np.mean(values)
    return mean, count


def log_contour_segments(values, level):
    """Return every contour branch in log-parameter coordinates."""
    finite = values[np.isfinite(values)]
    if not len(finite) or not finite.min() < level < finite.max():
        return []
    probe = Figure()
    axis = probe.subplots()
    result = axis.contour(
        np.log10(figure3.GRID), np.log10(figure3.GRID), np.ma.masked_invalid(values), levels=[level], corner_mask=False
    )
    return [segment.copy() for segment in result.allsegs[0] if len(segment) > 1]


def render(grids, levels, factor, *, scope):
    figure, axes = plt.subplots(1, len(levels), figsize=(4.3 * len(levels), 5.6), squeeze=False)
    figure.subplots_adjust(left=0.065, right=0.98, bottom=0.24, top=0.72, wspace=0.32)
    vertices, statuses = [], []
    for index, (axis, level) in enumerate(zip(axes.flat, levels)):
        for policy in figure3.POLICIES:
            segments = log_contour_segments(grids[policy][0], level)
            finite = grids[policy][0][np.isfinite(grids[policy][0])]
            statuses.append(
                dict(
                    scope=scope,
                    level=level,
                    policy=policy,
                    branches=len(segments),
                    minimum_mean_tv=float(finite.min()) if len(finite) else None,
                    maximum_mean_tv=float(finite.max()) if len(finite) else None,
                )
            )
            if policy == "StructureM9" and not segments:
                axis.text(
                    0.04,
                    0.94,
                    "No Structure contour within grid",
                    transform=axis.transAxes,
                    va="top",
                    fontsize=9,
                    color=COLORS[policy],
                )
            for branch, segment in enumerate(segments):
                x, y = 10 ** segment[:, 0], 10 ** segment[:, 1]
                axis.plot(x, y, color=COLORS[policy], lw=1.8)
                for point, (alpha, q) in enumerate(zip(x, y)):
                    vertices.append(
                        dict(scope=scope, level=level, curve=policy, branch=branch, point=point, alpha=alpha, q=q)
                    )
                if policy == "StructureM9":
                    predicted = y * factor
                    axis.plot(x, predicted, color=COLORS["OpinionM9"], ls="--", lw=1.6)
                    for point, (alpha, q) in enumerate(zip(x, predicted)):
                        vertices.append(
                            dict(
                                scope=scope,
                                level=level,
                                curve="Opinion predicted",
                                branch=branch,
                                point=point,
                                alpha=alpha,
                                q=q,
                            )
                        )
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
        axis.tick_params(labelsize=9.5)
        axis.set_title(rf"({chr(97 + index)}) Mean $TV(I_p)={level:g}$", loc="left", fontsize=12)
    figure.text(0.065, 0.95, "Observed and predicted polarization-variation contours", fontsize=17, weight="bold")
    scope_text = (
        "Repost probabilities pooled (same cohort as Figure 3d-f)"
        if scope == "pooled_p"
        else "No reposting (p=0), matching the baseline in Figure 3g"
    )
    figure.text(
        0.065,
        0.89,
        "All three batches; both $k_h=0$; one terminal KDE opinion peak. " + scope_text,
        fontsize=10,
        color="#52606D",
    )
    handles = [
        Line2D([], [], color=COLORS["StructureM9"], lw=1.8, label="Structure observed"),
        Line2D([], [], color=COLORS["OpinionM9"], lw=1.8, label="Opinion observed"),
        Line2D(
            [],
            [],
            color=COLORS["OpinionM9"],
            lw=1.6,
            ls="--",
            label=rf"Initial-ratio prediction: $q_O={factor:.3f}q_S$",
        ),
    ]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.845), ncol=3, frameon=False, fontsize=10)
    figure.text(
        0.065,
        0.10,
        "All contour branches are retained. Lines use linear interpolation on the log-parameter grid; no confidence bands are shown.",
        fontsize=9.5,
        color="#52606D",
    )
    figure.text(
        0.065,
        0.05,
        "The dashed curve shifts the complete Structure level set by the initial R/V factor; it is not fitted to the Opinion results.",
        fontsize=9.5,
        color="#52606D",
    )
    return figure, vertices, statuses


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, action="append", required=True)
    parser.add_argument("--origin", action="append", required=True)
    parser.add_argument("--figure3-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--levels", type=float, nargs="+", default=[1.0, 1.2, 1.4])
    args = parser.parse_args(argv)
    args.figure3_output = resolve_path(args.figure3_output, base=Path.cwd())
    source = json.loads((args.figure3_output / "figure3_sources.json").read_text())
    databases = [resolve_path(path, base=Path.cwd()).resolve(strict=True) for path in args.database]
    before = figure3.source_state(databases)
    figure3.validate_source_snapshot(before, source["source_before"], base=args.figure3_output)
    rows = figure3.read_scalar_statistics(databases, origins=args.origin)
    rows = [row for row in rows if row.post_retain_count == 0 and row.recsys_type in figure3.POLICIES]
    if len(rows) != source["selected_no_history_rows"]:
        raise ValueError("cohort differs from the Figure 3 selection")
    setup_paper_params()
    args.output.mkdir(parents=True, exist_ok=True)
    vertices, cells, outputs, coverage, statuses = [], [], [], {}, []
    for scope, p in [("pooled_p", None), ("p0", 0.0)]:
        grids = {policy: mean_tv_grid(rows, policy, repost=p) for policy in figure3.POLICIES}
        figure, points, case_status = render(grids, args.levels, source["initial_prediction_factor"], scope=scope)
        vertices.extend(points)
        statuses.extend(case_status)
        coverage[scope] = {}
        for policy, (mean, count) in grids.items():
            coverage[scope][policy] = dict(
                runs=int(count.sum()),
                minimum=int(count.min()),
                maximum=int(count.max()),
                empty_cells=int((count == 0).sum()),
            )
            for i, q in enumerate(figure3.GRID):
                for j, alpha in enumerate(figure3.GRID):
                    cells.append(
                        dict(
                            scope=scope,
                            policy=policy,
                            alpha=alpha,
                            q=q,
                            n=int(count[i, j]),
                            mean_tv=float(mean[i, j]) if np.isfinite(mean[i, j]) else None,
                        )
                    )
        for extension in (".pdf", ".png"):
            path = args.output / (f"tv_contours_{scope}" + extension)
            kwargs = dict(dpi=175, pil_kwargs={"optimize": True}) if extension == ".png" else {}
            figure.savefig(path, facecolor="white", **kwargs)
            outputs.append(path)
            if path.stat().st_size >= 1024**2:
                raise ValueError("review figure exceeds the 1 MiB retention limit")
        plt.close(figure)
    figure3.write_csv(args.output / "tv_contour_vertices.csv", vertices)
    figure3.write_csv(args.output / "tv_contour_cells.csv", cells)
    after = figure3.source_state(databases)
    if before != after:
        raise RuntimeError("input database or existing sidecar changed")
    receipt = dict(
        schema="ehk-tv-initial-activity-contours-v1",
        path_base="manifest-directory",
        source_before=figure3.portable_source_state(before, base=args.output),
        source_after=figure3.portable_source_state(after, base=args.output),
        source_unchanged=True,
        figure3_source_manifest_sha256=figure3.sha(args.figure3_output / "figure3_sources.json"),
        levels=args.levels,
        initial_prediction_factor=source["initial_prediction_factor"],
        coverage=coverage,
        contour_coverage=statuses,
        interpolation="linear on log10(alpha),log10(q) grid; all branches; cells with no single-peak runs masked",
        fitted_to_opinion=False,
        confidence_bands=False,
        source_code_sha256=figure3.sha(Path(__file__)),
        outputs=figure3.output_manifest(outputs, base=args.output),
    )
    (args.output / "tv_contour_sources.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    main()
