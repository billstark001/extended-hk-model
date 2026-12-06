"""Render canonical TV(Ip) by recommendation/history row and repost-rate column.

The input reader authenticates the current measurement protocol and projects
scalar statistics from immutable SQLite snapshots. TV uses the saved full
observed trajectory and the same terminal-single-peak filter as Figure 3d--f.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from common.io.references import resolve_path, source_hashes
from common.plotting import setup_paper_params
from ehk.metrics.protocol import METRIC_REVISION
from experiments.paper.main_scan import figure3, plot
from experiments.paper.mechanisms.network_structure.grouped_summary import history_in_scope

CONFIGURATIONS = (
    ("StructureM9", 0, "Structure"),
    ("OpinionM9", 0, "Opinion"),
    ("OpinionM9", 2, "Opinion"),
    ("OpinionM9", 6, "Opinion"),
)
REPOST_RATES = (0.0, 0.1, 0.25, 0.5)


def collect_cells(rows):
    available, selected = Counter(), defaultdict(list)
    for row in rows:
        key = (row.recsys_type, row.post_retain_count, row.repost_rate, row.decay, row.rewiring)
        available[key] += 1
        if (
            row.last_opinion_peak_count == 1
            and row.pathway_integral is not None
            and row.p_backdrop is not None
            and math.isfinite(row.p_backdrop)
        ):
            selected[key].append(row.p_backdrop)
    cells = []
    for policy, history, _ in CONFIGURATIONS:
        for p in REPOST_RATES:
            for q in figure3.GRID:
                for alpha in figure3.GRID:
                    key = (policy, history, p, alpha, q)
                    values = np.asarray(selected[key], dtype=float)
                    cells.append(
                        dict(
                            policy=policy,
                            kh=history,
                            p=p,
                            alpha=alpha,
                            q=q,
                            n_available=available[key],
                            n=len(values),
                            mean_tv=float(values.mean()) if len(values) else None,
                            sd_tv=float(values.std()) if len(values) else None,
                        )
                    )
    return cells


def grids_for(cells, policy, history, p):
    mean = np.full((8, 8), np.nan)
    count = np.zeros((8, 8), dtype=int)
    for row in cells:
        if (row["policy"], row["kh"], row["p"]) != (policy, history, p):
            continue
        i = list(figure3.GRID).index(row["q"])
        j = list(figure3.GRID).index(row["alpha"])
        if row["mean_tv"] is not None:
            mean[i, j] = row["mean_tv"]
        count[i, j] = row["n"]
    return mean, count


def render(cells, *, scale=plot.TV_SCALE, counts=False):
    fig, axes = plt.subplots(4, 4, figsize=(13.2, 13.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.88, bottom=0.105, top=0.89, hspace=0.16, wspace=0.12)
    cmap = plt.get_cmap("Greys") if counts else plot.paper_colormap(scale)
    norm = Normalize(0, 36) if counts else Normalize(*scale.limits)
    labels = [".005", ".01", ".03", ".05", ".1", ".3", ".5", "1"]
    for i, (policy, history, name) in enumerate(CONFIGURATIONS):
        for j, p in enumerate(REPOST_RATES):
            axis = axes[i, j]
            mean, count = grids_for(cells, policy, history, p)
            values = count if counts else np.ma.masked_invalid(mean)
            image = axis.imshow(values, origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
            axis.set_xticks(range(8), labels, rotation=90)
            axis.set_yticks(range(8), labels)
            axis.tick_params(labelsize=10, length=3)
            if i == 0:
                axis.set_title(rf"$p={p:g}$", fontsize=15, pad=10)
            if i == 3:
                axis.set_xlabel(r"influence ($\alpha$)", fontsize=12)
            if j == 0:
                axis.set_ylabel(r"rewiring ($q$)", fontsize=12)
            if counts:
                for a in range(8):
                    for b in range(8):
                        axis.text(
                            b,
                            a,
                            str(count[a, b]),
                            ha="center",
                            va="center",
                            fontsize=7.5,
                            color="white" if count[a, b] >= 20 else "#222222",
                        )
        position = axes[i, 0].get_position()
        fig.text(
            0.018,
            (position.y0 + position.y1) / 2,
            rf"{name}, $k_h={history}$",
            rotation=90,
            ha="center",
            va="center",
            fontsize=14,
        )
    cax = fig.add_axes((0.915, 0.15, 0.018, 0.69))
    bar = fig.colorbar(image, cax=cax)
    if counts:
        bar.set_ticks([0, 6, 12, 18, 24, 30, 36])
        bar.set_label("Single-peak runs contributing to the mean", fontsize=12, labelpad=12)
    else:
        bar.set_ticks(scale.ticks)
        bar.formatter = plot.paper_tick_formatter(scale)
        bar.update_ticks()
        bar.set_label(r"Mean $TV(I_p)$, one terminal opinion peak", fontsize=12, labelpad=12)
    bar.ax.tick_params(labelsize=11)
    title = (
        "Sample counts for TV cells" if counts else "Polarization variation by recommendation, history and reposting"
    )
    fig.text(0.105, 0.97, title, fontsize=18, weight="bold")
    fig.text(
        0.105,
        0.935,
        r"Canonical revision-6 statistics; all three batches; $\epsilon=.45$, $N=500$.",
        fontsize=11,
        color="#52606D",
    )
    foot = (
        "Counts use the same terminal-single-peak and finite-TV selection as the mean panels."
        if counts
        else f"White: no qualifying runs. Shared linear scale {scale.limits[0]:g}--{scale.limits[1]:g}; values beyond the limits saturate."
    )
    fig.text(0.105, 0.032, foot, fontsize=10, color="#52606D")
    return fig


def check_pooled_figure3(cells, output):
    history_scope = json.loads((output / "figure3_sources.json").read_text())["history_scope"]
    source_path = output / "cells.csv"
    errors = []
    with source_path.open(newline="") as stream:
        references = [row for row in csv.DictReader(stream) if row["metric"].startswith("TV")]
    for ref in references:
        own = [
            row
            for row in cells
            if row["policy"] == ref["policy"]
            and history_in_scope(row["policy"], row["kh"], history_scope)
            and row["alpha"] == float(ref["alpha"])
            and row["q"] == float(ref["q"])
        ]
        n = sum(row["n"] for row in own)
        if n != int(ref["n"]) or n == 0:
            raise ValueError("TV facet counts differ from the selected Figure 3 scope")
        value = sum(row["n"] * row["mean_tv"] for row in own if row["n"]) / n
        errors.append(abs(value - float(ref["mean"])))
    if len(errors) != 128 or max(errors) >= 1e-12:
        raise ValueError("TV facet means differ from the selected Figure 3 scope")
    return dict(
        cells_checked=len(errors),
        history_scope=history_scope,
        maximum_mean_difference=max(errors),
        reference_cells_sha256=figure3.sha(source_path),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, action="append", required=True)
    parser.add_argument("--origin", action="append", required=True)
    parser.add_argument("--figure3-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    databases = [resolve_path(path, base=Path.cwd()).resolve(strict=True) for path in args.database]
    before = figure3.source_state(databases)
    args.figure3_output = resolve_path(args.figure3_output, base=Path.cwd())
    reference = json.loads((args.figure3_output / "figure3_sources.json").read_text())
    figure3.validate_source_snapshot(before, reference["source_before"], base=args.figure3_output)
    rows = figure3.read_scalar_statistics(databases, origins=args.origin)
    rows = [row for row in rows if row.name.startswith("s_grad")]
    expected = {(policy, history) for policy, history, _ in CONFIGURATIONS}
    if not rows or any(
        (row.recsys_type, row.post_retain_count) not in expected
        or row.tolerance != 0.45
        or row.repost_rate not in REPOST_RATES
        or row.decay not in figure3.GRID
        or row.rewiring not in figure3.GRID
        for row in rows
    ):
        raise ValueError("unexpected main-scan parameters")
    cells = collect_cells(rows)
    if sum(row["n_available"] for row in cells) != len(rows):
        raise ValueError("facet cells do not cover the selected statistics")
    agreement = check_pooled_figure3(cells, args.figure3_output)
    figures = args.output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    setup_paper_params()
    outputs = []
    zero_scale = plot.ColorScale("YlGnBu", (0.0, 2.0), (0.0, 0.5, 1.0, 1.5, 2.0))
    for stem, scale, counts in [
        ("tv_history_by_p", plot.TV_SCALE, False),
        ("tv_history_by_p_zero_scale", zero_scale, False),
        ("tv_history_by_p_counts", plot.TV_SCALE, True),
    ]:
        fig = render(cells, scale=scale, counts=counts)
        for ext in (".pdf", ".png"):
            path = figures / (stem + ext)
            kwargs = dict(dpi=155, pil_kwargs={"optimize": True}) if ext == ".png" else {}
            fig.savefig(path, facecolor="white", **kwargs)
            if path.stat().st_size >= 1024**2:
                raise ValueError("review figure exceeds the 1 MiB artifact limit")
            outputs.append(path)
        plt.close(fig)
    cells_path = args.output / "cells.csv"
    figure3.write_csv(cells_path, cells)
    outputs.append(cells_path)
    coverage = []
    for policy, history, _ in CONFIGURATIONS:
        for p in REPOST_RATES:
            own = [row for row in cells if (row["policy"], row["kh"], row["p"]) == (policy, history, p)]
            finite = [row["mean_tv"] for row in own if row["n"]]
            coverage.append(
                dict(
                    policy=policy,
                    kh=history,
                    p=p,
                    available=sum(row["n_available"] for row in own),
                    single_peak_runs=sum(row["n"] for row in own),
                    empty_cells=sum(row["n"] == 0 for row in own),
                    minimum_n=min(row["n"] for row in own),
                    maximum_n=max(row["n"] for row in own),
                    minimum_mean=min(finite),
                    maximum_mean=max(finite),
                    means_below_paper_scale=sum(v < 0.5 for v in finite),
                    means_above_paper_scale=sum(v > 2 for v in finite),
                )
            )
    after = figure3.source_state(databases)
    if before != after:
        raise RuntimeError("input DB or existing sidecar changed")
    receipt = dict(
        schema="ehk-tv-history-p-facets-v1",
        generated_utc=datetime.now(timezone.utc).isoformat(),
        path_base="manifest-directory",
        source_before=figure3.portable_source_state(before, base=args.output),
        source_after=figure3.portable_source_state(after, base=args.output),
        source_unchanged=True,
        source_rows=len(rows),
        source_origins=dict(Counter(row.origin for row in rows)),
        metric_revision=METRIC_REVISION,
        scalar_projection=True,
        raw_runs_opened=False,
        tv_definition="saved full-trajectory sum of absolute successive Ip changes",
        selection="one terminal KDE opinion peak; pathway_integral present; finite p_backdrop",
        manual_baseline_shift=False,
        recomputed_metrics=False,
        pooled_figure3_check=agreement,
        color_scales=dict(paper=[0.5, 2.0], screenshot_comparison=[0.0, 2.0]),
        coverage=coverage,
        source_code_path_base="model-repository",
        source_code_sha256=source_hashes(
            [Path(__file__).with_name(name) for name in ("tv_facets.py", "figure3.py", "plot.py")],
            root=Path(__file__).resolve().parents[3],
        ),
        outputs=figure3.output_manifest(outputs, base=args.output),
    )
    (args.output / "facet_sources.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(pooled_figure3_check=agreement, coverage=coverage), indent=2))


if __name__ == "__main__":
    main()
