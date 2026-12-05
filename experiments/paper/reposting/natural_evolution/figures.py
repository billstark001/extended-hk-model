"""Render d–f from authenticated portable tables; no measurement or estimators.

The main mixture gives each fixed parameter cell equal total weight. Per-cell
supplements retain the individual simulation summaries and their missingness.
All box coordinates are computed by analysis, never by this renderer.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import cast

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from numpy.typing import NDArray

from common.experiments.plans import freeze_manifest
from common.io.json import atomic_json, sha
from common.io.paths import reject_output_overlap
from common.io.references import resolve_path
from common.plotting import plt_figure, plt_save_and_close, setup_paper_params
from common.plotting.figures import decorate
from experiments.paper.reposting.natural_evolution.analysis import AnalysisTables
from experiments.paper.reposting.natural_evolution.figure_style import (
    CHANNEL_COLORS,
    CHANNELS,
    EVENT_HATCHES,
    P_VALUES,
    POLICIES,
)

PANELS = {"d": ("mean_count",), "e": ("loss_intensity", "regeneration_intensity"), "f": ("rmst",)}
TITLES = {"d": "Bridge stock", "e": "Qualification turnover", "f": "Continuous qualification"}
OUTPUT_STEMS = {"d": "bridge_stock", "e": "qualification_turnover", "f": "continuous_qualification"}


def _figure(rows: int, columns: int, *, hw_ratio: float, total_width: float) -> tuple[Figure, NDArray[np.object_]]:
    figure, axes = plt_figure(rows, columns, hw_ratio=hw_ratio, total_width=total_width, squeeze=False)
    normalized = np.asarray(axes, dtype=object)
    if normalized.shape != (rows, columns):
        raise ValueError("shared figure helper returned an unexpected axes shape")
    return figure, normalized


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _jitter(identifier, metric, channel):
    key = f"{identifier}:{metric}:{channel}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") / (2**32 - 1) - 0.5


def _box_at(ax, record, position, width, color, hatch):
    box = dict(
        label="",
        q1=record["q1"],
        med=record["median"],
        q3=record["q3"],
        whislo=record["whisker_low"],
        whishi=record["whisker_high"],
        fliers=[],
    )
    ax.bxp(
        [box],
        positions=[position],
        widths=width,
        manage_ticks=False,
        showfliers=False,
        patch_artist=True,
        boxprops=dict(facecolor=color, edgecolor=color, alpha=0.35, hatch=hatch),
        medianprops=dict(color=color, linewidth=1.4),
        whiskerprops=dict(color=color, linewidth=0.8),
        capprops=dict(color=color, linewidth=0.8),
    )
    ax.scatter([position], [record["mean"]], marker="D", s=12, color=color, zorder=4)


def _draw(ax, panel, policy, summaries, points, *, tau, level="equal_cell", cell="all", channels=CHANNELS):
    metrics = PANELS[panel]
    categories = [(metric, channel) for metric in metrics for channel in channels]
    width = 0.78 / len(categories)
    boxes = {
        (row["p"], row["metric"], row["channel"]): row
        for row in summaries
        if row.get("level") == level
        and row.get("parameter_cell") == cell
        and row.get("pathway") == "all"
        and row.get("policy") == policy
        and row.get("metric") in metrics
    }
    samples = [
        row
        for row in points
        if row.get("policy") == policy
        and row.get("channel") in channels
        and row.get("metric") in metrics
        and (cell == "all" or row.get("parameter_cell") == cell)
    ]
    p_values = tuple(p for p in P_VALUES if any(row["p"] == p for row in points))
    for p_index, p in enumerate(p_values):
        counts = {}
        for category, (metric, channel) in enumerate(categories):
            position = p_index + (category - (len(categories) - 1) / 2) * width
            box = boxes.get((p, metric, channel))
            valid = box is not None and box.get("status") == "estimated" and _finite(box.get("q1"))
            color = CHANNEL_COLORS[channel]
            if valid:
                _box_at(ax, box, position, width * 0.83, color, EVENT_HATCHES.get(metric, ""))
            else:
                # Axis-relative placement marks unavailable estimates, never a
                # fabricated numerical zero (which remains valid on symlog).
                ax.plot([position], [0.025], transform=ax.get_xaxis_transform(), marker="x", color=".55", ms=4)
            chosen = [row for row in samples if row["p"] == p and row["channel"] == channel and row["metric"] == metric]
            for row in chosen:
                jitter = _jitter(row["id"], metric, channel) * width * 0.6
                if _finite(row.get("value")):
                    ax.scatter(
                        [position + jitter],
                        [row["value"]],
                        s=7,
                        linewidths=0,
                        alpha=0.32,
                        color=color if valid else ".6",
                        zorder=3,
                    )
                elif panel == "f" and _finite(row.get("lower")) and _finite(row.get("upper")):
                    ax.plot([position + jitter] * 2, [row["lower"], row["upper"]], color=".65", lw=0.55, alpha=0.45)
            counts[channel, metric] = (int(box["valid_n"]), int(box["selected_n"])) if box else (0, 0)
        if panel == "e":
            lines = [
                f"{channel} {counts[channel, metrics[0]][0]}/{counts[channel, metrics[1]][0]}·{counts[channel, metrics[0]][1]}"
                for channel in channels
            ]
        else:
            lines = [
                f"{channel} {counts[channel, metrics[0]][0]}/{counts[channel, metrics[0]][1]}" for channel in channels
            ]
        ax.text(
            p_index,
            -0.16,
            "\n".join(lines),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=6.2,
            linespacing=1.1,
        )
    ax.set_xlim(-0.55, len(p_values) - 0.45)
    ax.set_xticks(range(len(p_values)), [f"{p:g}" for p in p_values])
    ax.set_xlabel("Repost probability p", labelpad=3)
    if panel == "f":
        ax.set_ylim(-0.03 * tau, 1.06 * tau)
        ax.set_ylabel(f"RMST{tau:g} (native rounds)")
    else:
        ax.set_yscale("symlog", linthresh=1, linscale=0.6)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Mean compatible holders" if panel == "d" else "Events / 1,000 risk holder-rounds")
    ax.set_title(f"{policy} · {TITLES[panel]}", fontsize=10)


def _legend(fig, *, turnover):
    handles = [Patch(facecolor=CHANNEL_COLORS[c], edgecolor=CHANNEL_COLORS[c], alpha=0.45, label=c) for c in CHANNELS]
    if turnover:
        handles += [
            Patch(facecolor="white", edgecolor=".4", label="Loss: active risk"),
            Patch(facecolor="white", edgecolor=".4", hatch="///", label="Regeneration: seen-inactive risk"),
        ]
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(rect=(0, 0, 1, 0.90))
    else:
        fig.subplots_adjust(top=0.90)
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=len(handles), frameon=False, fontsize=9
    )


def _decorate(axes, labels):
    decorate(axes)
    for ax, label in zip(axes.flat, labels):
        ax.texts[-1].set_text(label)


def _save(fig, stem):
    _verify_header(fig)
    # Common sizing/style and PDF/PNG saving are shared with the other papers.
    with matplotlib.rc_context({"svg.hashsalt": stem.name}):
        fig.savefig(stem.parent / (stem.name + ".svg"), metadata={"Date": None}, bbox_inches="tight")
        plt_save_and_close(fig, str(stem))
    _verify_header(fig)
    return [stem.name + suffix for suffix in (".pdf", ".png", ".svg")]


def _coverage_labels(receipt):
    """Keep design coverage distinct from measured and source-available coverage."""
    profile = receipt.get("study_profile")
    selected = receipt.get("selected_runs", 0)
    measured = receipt.get("measured_runs", 0)
    unavailable = receipt.get("unavailable_runs", 0)
    unresolved = receipt.get("unresolved_runs", 0)
    labels = []
    if profile == "smoke":
        cap = receipt.get("source_cap")
        labels.append(f"SMOKE — source cap {cap} native rounds" if cap is not None else "SMOKE")
    if receipt.get("preliminary"):
        labels.append("PRELIMINARY")
    if receipt.get("partial_source_coverage"):
        labels.append(f"SOURCE UNAVAILABLE: {unavailable}/{selected}")
    caption = (
        f"Measured {measured}/{selected} selected runs; source-unavailable {unavailable}; unresolved {unresolved}."
    )
    return " · ".join(labels), caption


def _banner(fig, text):
    if text:
        return fig.suptitle(text, fontsize=11, y=0.992, va="top")
    return None


def _verify_header(fig):
    fig.canvas.draw()
    title = fig._suptitle
    if title is not None:
        renderer = fig.canvas.get_renderer()
        if any(
            title.get_window_extent(renderer).overlaps(legend.get_window_extent(renderer)) for legend in fig.legends
        ):
            raise ValueError("figure header and legend overlap")


def _plot_data(analysis_directory, output_directory, *, horizon, tau, window_kind):
    """Query only the small plotted slice, never all sensitivity records."""
    reject_output_overlap(output_directory, (analysis_directory,))
    with AnalysisTables(analysis_directory) as tables:
        source_receipt = tables.receipt
        reject_output_overlap(output_directory, (entry["path"] for entry in tables.binding["protected_inputs"]))
        base = dict(scope="union", window_kind=window_kind, horizon=horizon, channel=CHANNELS)
        plain = dict(
            base,
            metric=("mean_count", "loss_intensity", "regeneration_intensity"),
            tau=None,
            weighting=None,
            entry_class=None,
        )
        survival = dict(base, metric="rmst", tau=tau, weighting="holder", entry_class="onset_known")
        summaries = list(tables.rows("box_summaries", filters=dict(plain, pathway="all")))
        summaries.extend(tables.rows("box_summaries", filters=dict(survival, pathway="all")))
        points = list(tables.rows("run_metrics", filters=plain))
        points.extend(tables.rows("run_metrics", filters=survival))
    return summaries, points, source_receipt


def render(analysis_directory, output_directory, *, horizon=128, tau=16, window_kind="epoch_age"):
    """Render main d/e/f and per-cell sensitivity grids from offline tables."""
    analysis_directory = resolve_path(analysis_directory, base=Path.cwd())
    output = Path(output_directory).resolve()
    summaries, points, source_receipt = _plot_data(
        analysis_directory, output_directory, horizon=horizon, tau=tau, window_kind=window_kind
    )
    if not summaries:
        raise ValueError("requested horizon/tau/window has no exported analysis")
    output.mkdir(parents=True, exist_ok=True)
    binding = dict(
        schema=1,
        analysis_receipt_sha256=sha(analysis_directory / "analysis_receipt.json"),
        horizon=horizon,
        tau=tau,
        window_kind=window_kind,
        source_sha256=sha(__file__),
        style_sha256=sha(Path(__file__).with_name("figure_style.py")),
        matplotlib_version=matplotlib.__version__,
    )
    freeze_manifest(output / "render_manifest.json", binding)
    setup_paper_params()
    figures = []
    banner, coverage_caption = _coverage_labels(source_receipt)
    footer = (
        coverage_caption
        + "\nEach point is one simulation summary; boxes use equal cell weights. Dots/diamonds: runs/mean. "
        "Numbers: valid/selected (turnover: loss-valid/regen-valid·selected).\n"
        "×: unavailable aggregate; gray duration intervals: censoring bounds, not confidence intervals. "
        "O/P are overlapping qualification channels; f excludes unknown onsets."
    )
    if source_receipt.get("preliminary"):
        footer = "PRELIMINARY — incomplete selected design; unsupported cells remain NA.\n" + footer
    for panel in PANELS:
        fig, axes = _figure(2, 1, hw_ratio=0.51, total_width=10)
        for ax, policy in zip(axes.flat, POLICIES):
            _draw(ax, panel, policy, summaries, points, tau=tau)
        _decorate(axes, [f"({panel}1)", f"({panel}2)"])
        _legend(fig, turnover=panel == "e")
        _banner(fig, banner)
        fig.supxlabel(footer, fontsize=7)
        figures.extend(_save(fig, output / OUTPUT_STEMS[panel]))
    fig, axes = _figure(2, 3, hw_ratio=0.9, total_width=17)
    for row, policy in enumerate(POLICIES):
        for column, panel in enumerate(PANELS):
            _draw(axes[row, column], panel, policy, summaries, points, tau=tau)
    _decorate(axes, ["(d1)", "(e1)", "(f1)", "(d2)", "(e2)", "(f2)"])
    _legend(fig, turnover=True)
    _banner(fig, banner)
    fig.supxlabel(footer, fontsize=7)
    figures.extend(_save(fig, output / "bridge_dynamics"))
    first = {row["parameter_cell"]: row for row in points}
    cells = sorted(first, key=lambda cell: (first[cell]["alpha"], first[cell]["q"]))
    for panel in PANELS:
        fig, axes = _figure(2, len(cells), hw_ratio=0.95, total_width=max(10, 4.0 * len(cells)))
        for row, policy in enumerate(POLICIES):
            for column, cell in enumerate(cells):
                cell_axis = cast(Axes, axes[row, column])
                _draw(cell_axis, panel, policy, summaries, points, tau=tau, level="cell", cell=cell)
                cell_axis.set_title(f"{policy}\nα={first[cell]['alpha']:g}, q={first[cell]['q']:g}", fontsize=9)
        _decorate(axes, [f"({i + 1})" for i in range(2 * len(cells))])
        _legend(fig, turnover=panel == "e")
        _banner(fig, banner)
        fig.supxlabel("Per-cell distributions; unweighted linear quartiles within each cell.\n" + footer, fontsize=7)
        figures.extend(_save(fig, output / (OUTPUT_STEMS[panel] + "_by_cell")))
    receipt = dict(
        schema=1,
        status="passed",
        figures=figures,
        horizon=horizon,
        tau=tau,
        study_profile=source_receipt.get("study_profile"),
        source_cap=source_receipt.get("source_cap"),
        selected_runs=source_receipt.get("selected_runs"),
        measured_runs=source_receipt.get("measured_runs"),
        unavailable_runs=source_receipt.get("unavailable_runs"),
        partial_source_coverage=source_receipt.get("partial_source_coverage"),
        preliminary=source_receipt.get("preliminary"),
        analysis_study_id=source_receipt["study_id"],
        render_manifest_sha256=sha(output / "render_manifest.json"),
        files={name: sha(output / name) for name in figures},
        raw_simulations_read=False,
        collection_databases_read=False,
        statistical_estimators_run=False,
        main_box_quantiles="equal-cell weighted empirical left",
        cell_box_quantiles="linear type7",
    )
    atomic_json(output / "figure_receipt.json", receipt)
    plt.close("all")
    return receipt
