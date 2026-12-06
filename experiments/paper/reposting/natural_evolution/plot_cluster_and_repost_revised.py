"""Render revised Figure 4 and its policy-separated bridge supplement.

The upper row reads certified paper statistics; the lower row reads an
authenticated six-point bridge analysis. ``--preview`` draws an explicitly
incomplete layout without reading either source.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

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


def render_revised(records=None, cutoff=0.6, *, sample_label=None, bridge_data=None):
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
    if rows is None:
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
        bridge_lines.draw_line_panels((d, e, f), bridge_data["summaries"], policy="pooled", tau=bridge_data["tau"])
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
        help="Authenticated bridge analysis directory for d–f; no acquisition is started",
    )
    parser.add_argument("--output", type=Path, help="Directory for the main/supplement PDF/PNG/SVG and source tables")
    parser.add_argument(
        "--preview", action="store_true", help="Explicitly draw missing-data panels; read no statistics"
    )
    args = parser.parse_args(argv)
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
            else "Data pending: planned six-point study, 576 runs; line plots, policies pooled"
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
    figures = [(fig, stem)]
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
