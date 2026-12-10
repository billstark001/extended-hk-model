"""Render Figure 4 and its retained activity and bridge figures.

``--compact`` combines the bridge schematic with terminal peaks and O/P
stock/duration panels. The default retains the earlier six-panel layout.
Both read certified paper statistics and an authenticated six-point bridge
analysis; ``--recompose`` reuses saved components or small summary tables.
``--preview`` draws an incomplete six-panel layout without reading either source.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from common.io.json import atomic_json, sha
from common.io.paths import reject_output_overlap
from common.io.references import portable_path, resolve_path
from common.plotting import setup_paper_params
from ehk.analysis.locations import resolve_statistics_databases
from ehk.analysis.selection import read_statistics
from experiments.paper.mechanisms.network_structure.grouped_summary import history_in_scope
from experiments.paper.paths import REPOSTING_OUTPUT
from experiments.paper.reposting.natural_evolution import line_figures as bridge_lines
from experiments.paper.reposting.natural_evolution.plot_cluster_and_repost import _moving_curve, fit_uncertainty_limits

POLICIES = ("StructureM9", "OpinionM9")
GROUPS = (("PbS", False), ("PbS", True), ("SbP", False), ("SbP", True))
PEAK_COLORS = ("tab:blue", "tab:orange", "tab:green")
REPOST_COLORS = ("tab:blue", "tab:orange")
ACTIVITY_COLORS = ("tab:blue", "tab:cyan", "tab:red", "tab:orange")
STEM = "cluster_and_retweet_revised"
SUPPLEMENT_STEM = "bridge_dynamics_by_policy"
COMPACT_PANELS = {"a": "bridge mechanism schematic", "b": "O/P bridge stock", "c": "O/P continuous qualification", "d": "terminal opinion peaks"}


def select_cohort(records):
    """Pool the original design's complete history support, keeping run weights."""
    rows = [
        row
        for row in records
        if row.name.startswith("s_grad")
        and row.recsys_type in POLICIES
        and history_in_scope(row.recsys_type, row.post_retain_count, "original-design")
        and row.pathway_integral is not None
        and math.isfinite(row.pathway_integral)
    ]
    if not rows:
        raise ValueError("no finite gradation trajectories in the original history design")
    for row in rows:
        if row.repost_rate is None or not math.isfinite(row.repost_rate) or row.repost_rate < 0:
            raise ValueError(f"invalid repost rate: {row.origin}/{row.name}")
    return rows


def terminal_counts(rows, cutoff):
    """Count runs in terminal 1/2/3+ peak categories, never sum peak labels."""
    output = []
    for pathway, repost in GROUPS:
        for policy in POLICIES:
            subset = [
                row
                for row in rows
                if row.recsys_type == policy
                and (row.pathway_integral < cutoff) == (pathway == "PbS")
                and (row.repost_rate > 0) == repost
            ]
            observed = [row for row in subset if row.last_opinion_peak_count is not None]
            for row in observed:
                peak = row.last_opinion_peak_count
                if not math.isfinite(peak) or peak < 1 or int(peak) != peak:
                    raise ValueError(f"invalid terminal peak count: {row.origin}/{row.name}")
            counts = Counter(min(int(row.last_opinion_peak_count), 3) for row in observed)
            output.append(
                dict(
                    pathway=pathway,
                    repost=repost,
                    policy=policy,
                    n_selected=len(subset),
                    n_observed=len(observed),
                    **{f"peaks_{k}": counts[k] for k in (1, 2, 3)},
                    **{f"share_peaks_{k}": counts[k] / len(observed) if observed else None for k in (1, 2, 3)},
                )
            )
    return output


def window_cohort(rows):
    output = []
    for row in rows:
        if row.opinion_diff_seg_mean is None or row.opinion_diff_seg_std is None:
            continue
        mean = np.asarray(row.opinion_diff_seg_mean, dtype=float)
        spread = np.asarray(row.opinion_diff_seg_std, dtype=float)
        if (
            mean.shape != (5,)
            or spread.shape != (5,)
            or not np.isfinite(mean).all()
            or not np.isfinite(spread).all()
            or np.any(spread < 0)
            or np.any(mean < 0)
        ):
            raise ValueError(f"invalid five-window opinion statistics: {row.origin}/{row.name}")
        output.append(row)
    if not output:
        raise ValueError("no valid five-window opinion statistics")
    return output


def merged_windows(rows, cutoff=0.6):
    """Keep pathway/repost groups, sum late displacements and run-mean SDs.

    Saved marginal SDs do not identify the covariance between late windows,
    so they cannot supply the SD of their sum.
    """
    output = []
    for pathway, repost in GROUPS:
        subset = [
            row
            for row in rows
            if (row.repost_rate > 0) == repost and (row.pathway_integral < cutoff) == (pathway == "PbS")
        ]
        values = np.array(
            [
                [
                    row.opinion_diff_seg_mean[0],
                    row.opinion_diff_seg_mean[1],
                    sum(float(value) for value in row.opinion_diff_seg_mean[2:]),
                ]
                for row in subset
            ],
            dtype=float,
        )
        for index, interval in enumerate(("0-0.2", "0.2-0.4", "0.4-1.0")):
            output.append(
                dict(
                    pathway=pathway,
                    repost=repost,
                    interval=interval,
                    n=len(subset),
                    mean=float(values[:, index].mean()) if len(subset) else None,
                    between_run_sd=float(values[:, index].std(ddof=0)) if len(subset) else None,
                )
            )
    return output


def pending(ax, text, *, yscale_unknown=True):
    ax.text(0.5, 0.55, "Data pending", ha="center", va="center", transform=ax.transAxes, color="0.4", fontsize=12)
    ax.text(0.5, 0.40, text, ha="center", va="center", transform=ax.transAxes, color="0.4", fontsize=9, linespacing=1.5)
    if yscale_unknown:
        ax.set_yticks([])


def draw_terminal_panel(a, peaks, cutoff=.6):
    """Draw the unchanged terminal composition from its small summary table."""
    a.set_title("(a) Terminal opinion peaks", loc="left", pad=6)
    a.set_ylabel("Terminal peak composition")
    a.set_xticks(range(4), ["PbS, !R", "PbS, R", "SbP, !R", "SbP, R"])
    a.set_xlim(-0.55, 3.55)
    a.legend(
        handles=[
            Patch(facecolor=color, label=label)
            for color, label in zip(PEAK_COLORS, ("1 peak", "2 peaks", r"$\geq 3$ peaks"))
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        fontsize=9,
        handlelength=1,
        columnspacing=0.8,
        framealpha=1.0,
    )
    a.text(0.5, 0.835, "Left: structure   Right: opinion", ha="center", va="center", transform=a.transAxes, fontsize=9)
    # Headroom holds the annotations; a unit share still means exactly 100%.
    a.set_ylim(0, 1.3)
    a.set_yticks(np.linspace(0, 1, 5))
    a.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    if peaks is None:
        for preview_x in range(4):
            for offset in (-0.18, 0.18):
                a.add_patch(
                    plt.Rectangle(
                        (preview_x + offset - 0.15, 0.02), 0.30, 0.23, facecolor="none", edgecolor=".8", linestyle=":"
                    )
                )
        pending(
            a,
            r"Full statistics required" + "\n" + r"$I_w < 0.6$: PbS; $I_w \geq 0.6$: SbP".replace("0.6", f"{cutoff:g}"),
            yscale_unknown=False,
        )
    else:
        for group_index in range(4):
            for policy_index in range(2):
                record = peaks[2 * group_index + policy_index]
                x = group_index + (-0.18 if policy_index == 0 else 0.18)
                if record["n_observed"] == 0:
                    a.text(x, 0, "NA", ha="center", va="bottom", fontsize=8)
                    continue
                bottom = 0
                for category, color in zip((1, 2, 3), PEAK_COLORS):
                    value = record[f"share_peaks_{category}"]
                    a.bar(x, value, 0.30, bottom=bottom, color=color, edgecolor="white", linewidth=0.5)
                    bottom += value


def render_revised(records=None, cutoff=0.6, *, sample_label=None, bridge_data=None, bridge_channels=bridge_lines.CHANNELS, bridge_channel_spacing=0.):
    if not math.isfinite(cutoff):
        raise ValueError("cutoff must be finite")
    rows = select_cohort(records) if records is not None else None
    peaks = terminal_counts(rows, cutoff) if rows is not None else []
    windows = window_cohort(rows) if rows is not None else None
    activity = merged_windows(windows, cutoff) if windows is not None else []
    setup_paper_params()
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 6.9), layout="constrained")
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(w_pad=0.07, h_pad=0.10, wspace=0.06, hspace=0.13)
    if sample_label:
        fig.suptitle(sample_label, fontsize=10, color=".35")
    a, b, c, d, e, f = axes.flat

    draw_terminal_panel(a, peaks if rows is not None else None, cutoff)

    b.set_title("(b) Mean opinion change", loc="left", pad=6)
    b.set_ylabel("Mean cumulative opinion change")
    b.set_xlabel(r"Normalized time interval $t_n$")
    b.set_xticks(range(3), ["0-0.2", "0.2-0.4", "0.4-1.0"])
    b.set_xlim(-0.5, 2.5)
    if rows is None:
        pending(b, "PbS / SbP shown separately\nLast three windows summed")
        handles = [
            Patch(facecolor=color, edgecolor="black", alpha=0.5, label=pathway + (", R" if repost else ", !R"))
            for (pathway, repost), color in zip(GROUPS, ACTIVITY_COLORS)
        ]
        b.legend(handles=handles, loc="upper right", ncol=2, fontsize=9)
    else:
        for index, ((pathway, repost), color) in enumerate(zip(GROUPS, ACTIVITY_COLORS)):
            group = [item for item in activity if item["repost"] == repost and item["pathway"] == pathway]
            if group[0]["n"] == 0:
                continue
            mean = np.array([item["mean"] for item in group])
            spread = np.array([item["between_run_sd"] for item in group])
            b.bar(
                np.arange(3) + (index - 1.5) * 0.17,
                mean,
                0.17,
                yerr=spread,
                color=color,
                edgecolor="black",
                alpha=0.5,
                capsize=4,
                label=pathway + (", R" if repost else ", !R"),
            )
        b.legend(loc="upper right", ncol=2, fontsize=9)
    b.set_ylim(0, 0.5)

    c.set_title(r"(c) Mean op. diff. ($t_n \in [0.2,0.4)$)", loc="left", pad=6)
    c.set_xlabel(r"$I_w$")
    if windows is None:
        pending(c, "Original panel (f)\nRetained from the source PDF")
    else:
        density = [row.pathway_integral for row in rows if row.last_opinion_peak_count is not None]
        if not density:
            raise ValueError("no terminal opinion-peak observations")
        lo, hi = min(density) - 0.1, max(density) + 0.1
        means: list[float] = []
        spreads: list[float] = []
        for repost, color, label in zip((False, True), REPOST_COLORS, ("!R", "R")):
            x, mean, spread = _moving_curve(windows, repost, lo, hi)
            c.plot(x, mean, color=color, label=label)
            c.fill_between(x, mean - spread, mean + spread, color=color, alpha=0.1)
            means.extend(mean)
            spreads.extend(spread)
        fit_uncertainty_limits(c, means, spreads)
        c.legend()

    if bridge_data is None:
        specifications = (
            (d, "(d) Mean bridge count", "Time-averaged bridge holders", "Mean count: A / W"),
            (
                e,
                "(e) Loss and regeneration",
                "Events / 1,000 at-risk holder-rounds",
                "Loss: 1,000 L / A\nRegeneration: 1,000 R / I",
            ),
            (
                f,
                "(f) Continuous qualification",
                r"RMST$_{16}$ (simulation rounds)",
                "Continuous active episodes\nRestricted mean through 16 rounds",
            ),
        )
        for ax, title, ylabel, note in specifications:
            ax.set_title(title, loc="left")
            ax.set_xlabel(r"Repost probability $p$")
            ax.set_ylabel(ylabel)
            ax.set_xticks([0, 0.1, 0.25, 0.5], ["0", "0.1", "0.25", "0.5"])
            ax.set_xlim(-0.025, 0.525)
            ax.set_ylim(0, 1)
            pending(ax, "Line plots; policies pooled\n" + note)
        f.set_ylim(0, 16)
        f.set_yticks([0, 8, 16])
        d.legend(
            handles=[
                Line2D([], [], color=bridge_lines.CHANNEL_COLORS[channel], label=channel) for channel in ("U", "O", "P")
            ],
            ncol=3,
            loc="lower center",
            fontsize=9,
        )
    else:
        bridge_lines.draw_line_panels(
            (d, e, f), bridge_data["summaries"], policy="pooled", tau=bridge_data["tau"],
            channels=bridge_channels, channel_spacing=bridge_channel_spacing,
        )
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
    return fig, dict(rows=rows, peaks=peaks, windows=windows, activity=activity, bridge=bridge_data)


def write_csv(path, records):
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def _retain_axes(figure, indices, *, labels, width=13.8, height=3.45, vertical_bounds=(.205, .895)):
    """Reflow existing panel artists without changing their plotted statistics."""
    figure.set_layout_engine(None)
    axes = tuple(figure.axes)
    chosen = [axes[index] for index in indices]
    for axis in axes:
        if axis not in chosen:
            axis.remove()
    figure.set_size_inches(width, height)
    left, right, gap = .065, .990, .095
    bottom, top = vertical_bounds
    panel_width = (right - left - gap * (len(chosen) - 1)) / len(chosen)
    for index, (axis, label) in enumerate(zip(chosen, labels)):
        axis.set_position((left + index * (panel_width + gap), bottom, panel_width, top - bottom))
        title = axis.get_title(loc="left")
        axis.set_title(f"({label})" + title[title.index(")") + 1:], loc="left", pad=6)
    return figure


def export_compact(records, cutoff, bridge_data, schematic, output):
    """Keep O/P stock and duration beside terminal peaks; add a vector schematic."""
    quantitative, _ = render_revised(
        records, cutoff, bridge_data=bridge_data, bridge_channels=("O", "P"), bridge_channel_spacing=.008
    )
    _retain_axes(quantitative, (3, 5, 0), labels=("b", "c", "d"), height=3.25, vertical_bounds=(.19, .90))
    stock_axis = quantitative.axes[1]
    stock_display = dict(scale=stock_axis.get_yscale(), limits=list(stock_axis.get_ylim()), ticks=list(stock_axis.get_yticks()))
    activity, _ = render_revised(records, cutoff, bridge_data=bridge_data)
    _retain_axes(activity, (1, 2), labels=("a", "b"), width=9.2)
    files = []
    for figure, name in ((quantitative, STEM + "_quantitative"), (activity, "reposting_opinion_activity")):
        for suffix in (".pdf", ".png", ".svg"):
            path = output / (name + suffix)
            figure.savefig(path, dpi=220, bbox_inches=None)
            files.append(path.name)
        plt.close(figure)
    main_files, composition = compose_compact(schematic, output)
    files.extend(main_files)
    return files, dict(
        panels=COMPACT_PANELS,
        quantitative_canvas_inches=[13.8, 3.25],
        bridge_channels=["O", "P"],
        channel_horizontal_offsets={"O": -.004, "P": .004},
        retained_activity_asset="reposting_opinion_activity",
        activity_inserted_in_paper=False,
        retained_full_figure=STEM + "_full",
        stock_axis=stock_display,
        **composition,
    )


def compose_compact(schematic, output):
    """Combine existing vector components without opening any scientific data."""
    from pypdf import PdfReader, PdfWriter, Transformation

    diagram_page = PdfReader(schematic).pages[0]
    plots_page = PdfReader(output / (STEM + "_quantitative.pdf")).pages[0]
    width, lower_height = float(plots_page.mediabox.width), float(plots_page.mediabox.height)
    scale = width / float(diagram_page.mediabox.width)
    upper_height = float(diagram_page.mediabox.height) * scale
    writer = PdfWriter()
    page = writer.add_blank_page(width=width, height=lower_height + upper_height)
    page.merge_page(plots_page)
    page.merge_transformed_page(diagram_page, Transformation().scale(scale).translate(0, lower_height))
    main_pdf = output / (STEM + ".pdf")
    with main_pdf.open("wb") as stream:
        writer.write(stream)
    # Nested SVG viewports retain both sources' vector text and drawing elements.
    namespace = "http://www.w3.org/2000/svg"
    ET.register_namespace("", namespace)
    combined = ET.Element(f"{{{namespace}}}svg", dict(
        width=f"{width}pt", height=f"{lower_height + upper_height}pt",
        viewBox=f"0 0 {width} {lower_height + upper_height}",
    ))
    for source, y, height in (
        (schematic.with_suffix(".svg"), 0, upper_height),
        (output / (STEM + "_quantitative.svg"), upper_height, lower_height),
    ):
        part = ET.parse(source).getroot()
        part.attrib.update(x="0", y=str(y), width=str(width), height=str(height))
        combined.append(part)
    ET.ElementTree(combined).write(output / (STEM + ".svg"), encoding="utf-8", xml_declaration=True)
    subprocess.run([
        "pdftoppm", "-f", "1", "-singlefile", "-scale-to", "2200", "-png", str(main_pdf), str(output / STEM)
    ], check=True, capture_output=True)
    return [STEM + suffix for suffix in (".pdf", ".png", ".svg")], dict(
        schematic_pdf=str(schematic), schematic_sha256=sha(schematic),
        schematic_svg_sha256=sha(schematic.with_suffix(".svg")),
        figure_size_inches=[width / 72, (lower_height + upper_height) / 72],
        vector_composition=True,
    )


def recompose_compact(schematic, output, *, redraw_quantitative=False):
    """Refresh only the schematic and composite after checking saved components."""
    receipt_path = output / (STEM + "_receipt.json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("layout", {}).get("bridge_channels") != ["O", "P"]:
        raise ValueError("recomposition requires an existing compact O/P figure receipt")
    for suffix in (".pdf", ".svg"):
        name = STEM + "_quantitative" + suffix
        if sha(output / name) != receipt["figure_files"][name]:
            raise ValueError(f"saved quantitative component differs from its receipt: {name}")
    if redraw_quantitative:
        for kind in ("terminal_counts", "bridge_summaries"):
            name = STEM + "_" + kind + ".csv"
            if sha(output / name) != receipt["source_tables"][name]:
                raise ValueError(f"saved scientific summary differs from its receipt: {name}")
        with (output / (STEM + "_terminal_counts.csv")).open(encoding="utf-8", newline="") as stream:
            peaks: list[dict[str, Any]] = list(csv.DictReader(stream))
        for row in peaks:
            row["n_observed"] = int(row["n_observed"])
            for category in (1, 2, 3):
                field = f"share_peaks_{category}"
                row[field] = float(row[field]) if row[field] else None
        with (output / (STEM + "_bridge_summaries.csv")).open(encoding="utf-8", newline="") as stream:
            summaries: list[dict[str, Any]] = list(csv.DictReader(stream))
        for row in summaries:
            for field in ("p", "median", "q1", "q3"):
                row[field] = float(row[field]) if row[field] else None
        setup_paper_params()
        quantitative, axes = plt.subplots(1, 4, figsize=(13.8, 3.45))
        draw_terminal_panel(axes[0], peaks, receipt["cutoff"])
        bridge_lines.draw_line_panels(
            axes[1:], summaries, policy="pooled", tau=receipt["bridge"]["tau"],
            channels=("O", "P"), channel_spacing=.008,
        )
        _retain_axes(quantitative, (1, 3, 0), labels=("b", "c", "d"), height=3.25, vertical_bounds=(.19, .90))
        axes[0].grid(True, alpha=.3)
        axes[0].set_axisbelow(True)
        for suffix in (".pdf", ".png", ".svg"):
            name = STEM + "_quantitative" + suffix
            quantitative.savefig(output / name, dpi=220, bbox_inches=None)
            receipt["figure_files"][name] = sha(output / name)
        plt.close(quantitative)
        receipt["layout"]["channel_horizontal_offsets"] = {"O": -.004, "P": .004}
        receipt["layout"]["panels"] = COMPACT_PANELS
        receipt["layout"]["quantitative_canvas_inches"] = [13.8, 3.25]
        receipt["layout"]["quantitative_redrawn_from_saved_summaries"] = True
        receipt["full_layout"].setdefault("bridge_renderer_sha256", receipt["bridge"]["renderer_sha256"])
        receipt["bridge"]["renderer_sha256"] = sha(bridge_lines.__file__)
    files, composition = compose_compact(schematic, output)
    receipt["figure_size_inches"] = composition.pop("figure_size_inches")
    receipt["layout"].update(composition)
    receipt["layout"]["recomposed_from_saved_quantitative"] = True
    receipt["renderer_sha256"] = sha(__file__)
    receipt["figure_files"].update({name: sha(output / name) for name in files})
    atomic_json(receipt_path, receipt)
    return receipt


def record_compact_layout(receipt, compact_layout):
    """Keep retained six-panel display metadata separate from the compact main."""
    historical_fields = (
        "figure_size_inches", "panel_c_axes_fraction", "lower_panels", "layout", "intervals",
        "late_interval", "activity_spread", "activity_groups", "activity_y_limits", "panel_c",
    )
    receipt["full_layout"] = {key: receipt.pop(key) for key in historical_fields}
    receipt["full_layout"]["stock_axis"] = receipt["bridge"]["stock_axes"]["main"]
    receipt["bridge"]["stock_axes"]["main"] = compact_layout.pop("stock_axis")
    receipt["figure_size_inches"] = compact_layout.pop("figure_size_inches")
    receipt["layout"] = compact_layout


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, action="append")
    parser.add_argument("--origin", action="append", dest="origins")
    parser.add_argument("--analysis-id", action="append")
    parser.add_argument("--cutoff", type=float, default=0.6)
    parser.add_argument("--sample-label", help="Sample-scope label printed above the figure")
    parser.add_argument(
        "--bridge-analysis",
        type=Path,
        help="Authenticated bridge analysis for the quantitative panels; no acquisition is started",
    )
    parser.add_argument("--output", type=Path, help="Directory for the main/supplement PDF/PNG/SVG and source tables")
    parser.add_argument("--compact", action="store_true", help="Render Figure 4 with its schematic and O/P panels; retain the earlier full layout separately")
    parser.add_argument("--recompose", action="store_true", help="Refresh Figure 4 from saved components; read no source databases")
    parser.add_argument("--redraw-quantitative", action="store_true", help="With --recompose, redraw O/P panels from saved small summary CSVs")
    parser.add_argument("--bridge-schematic", type=Path, help="Vector bridge schematic PDF with a same-stem SVG; required by --compact or --recompose")
    parser.add_argument(
        "--preview", action="store_true", help="Explicitly draw missing-data panels; read no statistics"
    )
    args = parser.parse_args(argv)
    if args.recompose:
        if args.preview or args.compact or args.database or args.origins or args.analysis_id or args.bridge_analysis:
            parser.error("--recompose cannot be combined with scientific source selections or other rendering modes")
        if args.output is None or args.bridge_schematic is None:
            parser.error("--recompose requires --output and --bridge-schematic")
        schematic = args.bridge_schematic.resolve()
        if not schematic.is_file() or not schematic.with_suffix(".svg").is_file():
            parser.error("--bridge-schematic requires an existing PDF and same-stem SVG")
        receipt = recompose_compact(schematic, args.output.resolve(), redraw_quantitative=args.redraw_quantitative)
        print(json.dumps(dict(output=str(args.output.resolve() / STEM), **receipt), indent=2))
        return receipt
    if args.redraw_quantitative:
        parser.error("--redraw-quantitative requires --recompose")
    if args.compact:
        if args.preview or args.bridge_schematic is None:
            parser.error("--compact requires complete statistics and --bridge-schematic")
        args.bridge_schematic = args.bridge_schematic.resolve()
        if not args.bridge_schematic.is_file() or not args.bridge_schematic.with_suffix(".svg").is_file():
            parser.error("--bridge-schematic requires an existing PDF and same-stem SVG")
    elif args.bridge_schematic is not None:
        parser.error("--bridge-schematic requires --compact")
    if args.bridge_analysis is not None:
        args.bridge_analysis = resolve_path(args.bridge_analysis, base=Path.cwd())
    if args.preview and (args.database or args.origins or args.analysis_id or args.bridge_analysis):
        parser.error("--preview cannot be combined with statistics selections")
    if not args.preview and args.bridge_analysis is None:
        parser.error("--bridge-analysis is required for a complete figure; use --preview for an incomplete layout")
    databases = () if args.preview else resolve_statistics_databases(args.database)
    output = (args.output if args.output is not None else REPOSTING_OUTPUT.resolve() / "figures/revised").resolve()
    reject_output_overlap(output, databases)
    bridge_data = (
        bridge_lines.load_line_data(args.bridge_analysis, output) if args.bridge_analysis is not None else None
    )
    records = (
        None
        if args.preview
        else read_statistics(
            databases,
            mode="gradation",
            analysis_id=args.analysis_id,
            origins=tuple(args.origins) if args.origins else None,
        )
    )
    fig, data = render_revised(records, args.cutoff, sample_label=args.sample_label, bridge_data=bridge_data)
    output.mkdir(parents=True, exist_ok=True)
    stem = output / STEM
    fig.canvas.draw()
    # Coordinates allow an external PDF compositor to transplant original (f)
    # as vector graphics when only the historical figure is available locally.
    box = fig.axes[2].get_position()
    receipt = dict(
        preview=args.preview,
        cutoff=args.cutoff,
        sample_label=args.sample_label,
        path_schema=2,
        databases=[portable_path(path, base=output) for path in databases],
        database_sha256={portable_path(path, base=output): sha(path) for path in databases},
        renderer_sha256=sha(__file__),
        analysis_ids=sorted({row.analysis_id for row in data["rows"]}) if data["rows"] is not None else [],
        selected_runs=len(data["rows"]) if data["rows"] is not None else None,
        figure_size_inches=list(fig.get_size_inches()),
        panel_c_axes_fraction=list(box.bounds),
        lower_panels=(
            "d/e/f: median lines and Q1–Q3 bars; equal cell-by-policy mixture; no run scatter"
            if bridge_data
            else "Data pending: fixed six-point design, 576 runs; line plots, policies pooled"
        ),
        history_scope="Structure k_h=0; Opinion k_h=0,2,6; all saved runs equally weighted",
        terminal_axis="Each policy/pathway/repost bar normalized to 100%; terminal peaks 1, 2, >=3",
        layout=dict(
            figure_footer=False,
            terminal_legend="inside panel a",
            terminal_policy_note="inside panel a",
            terminal_axis_limits=list(fig.axes[0].get_ylim()),
            terminal_axis_ticks=list(fig.axes[0].get_yticks()),
            terminal_percent_unit=1.0,
        ),
        intervals=[[0, 0.2], [0.2, 0.4], [0.4, 1]],
        late_interval="Sum of saved per-run means at indices 2:5",
        activity_spread="Population SD between merged per-run means; not within-agent SD or confidence intervals",
        activity_groups="PbS,!R / PbS,R / SbP,!R / SbP,R; policies pooled within each group",
        activity_y_limits=list(fig.axes[1].get_ylim()),
        panel_c="Original moving-curve algorithm, second normalized-time window; unchanged smoothing and band",
        source_counts=dict(Counter(row.origin for row in data["rows"])) if data["rows"] is not None else {},
    )
    figures = [(fig, output / (STEM + "_full") if args.compact else stem)]
    if bridge_data is not None:
        figures.append((bridge_lines.render_policy_supplement(bridge_data), output / SUPPLEMENT_STEM))
        source = bridge_data["receipt"]
        receipt["bridge"] = dict(
            analysis_directory=portable_path(resolve_path(args.bridge_analysis, base=Path.cwd()), base=output),
            analysis_receipt_sha256=sha(args.bridge_analysis / "analysis_receipt.json"),
            source_binding_sha256=source["source_binding_sha256"],
            study_id=source["study_id"],
            selected_runs=source["selected_runs"],
            measured_runs=source["measured_runs"],
            unavailable_runs=source["unavailable_runs"],
            unresolved_runs=source["unresolved_runs"],
            preliminary=source["preliminary"],
            horizon=bridge_data["horizon"],
            tau=bridge_data["tau"],
            window_kind=bridge_data["window_kind"],
            main_weighting="Equal policy-by-parameter-cell strata; equal valid run weights within each stratum",
            supplement_weighting="Equal parameter cells separately within each policy",
            error_bars="Q1–Q3 of run summaries, not confidence intervals; line is weighted empirical median",
            cohorts="First union epoch; known-onset holder-balanced RMST; original unknown and censoring rules",
            turnover_styles={"loss": "solid", "regeneration": "dashed"},
            supplement_order=["OpinionM9", "StructureM9"],
            renderer_sha256=sha(bridge_lines.__file__),
            style_sha256=sha(Path(bridge_lines.__file__).with_name("figure_style.py")),
            raw_simulations_read=False,
            native_collection_databases_read=False,
        )
        receipt["bridge"]["stock_axes"] = {
            name: dict(
                scale=axis.get_yscale(),
                limits=list(axis.get_ylim()),
                ticks=[float(value) for value in axis.get_yticks()],
            )
            for name, axis in (
                ("main", fig.axes[3]),
                ("supplement_opinion", figures[1][0].axes[0]),
                ("supplement_structure", figures[1][0].axes[3]),
            )
        }
        receipt["bridge"]["stock_axis_rule"] = (
            "Padded log range covering displayed Q1–Q3; actual zeros use symlog; "
            "supplement policies share one stock scale and range"
        )
    figure_files = []
    # Fixed canvas bounds preserve the original panel-c coordinates.
    for figure, figure_stem in figures:
        for suffix in (".pdf", ".png", ".svg"):
            filename = str(figure_stem) + suffix
            figure.savefig(filename, dpi=220, bbox_inches=None)
            figure_files.append(Path(filename).name)
        plt.close(figure)
    if args.compact:
        compact_files, compact_layout = export_compact(records, args.cutoff, bridge_data, args.bridge_schematic, output)
        figure_files.extend(compact_files)
        record_compact_layout(receipt, compact_layout)
    write_csv(output / (STEM + "_terminal_counts.csv"), data["peaks"])
    write_csv(output / (STEM + "_activity.csv"), data["activity"])
    if bridge_data is not None:
        write_csv(output / (STEM + "_bridge_summaries.csv"), bridge_data["summaries"])
    receipt["figure_files"] = {name: sha(output / name) for name in figure_files}
    receipt["source_tables"] = {
        name: sha(output / name)
        for name, present in (
            (STEM + "_terminal_counts.csv", bool(data["peaks"])),
            (STEM + "_activity.csv", bool(data["activity"])),
            (STEM + "_bridge_summaries.csv", bridge_data is not None),
        )
        if present
    }
    atomic_json(output / (STEM + "_receipt.json"), receipt)
    print(json.dumps(dict(output=str(stem), **receipt), indent=2))
    return receipt


if __name__ == "__main__":
    main()
