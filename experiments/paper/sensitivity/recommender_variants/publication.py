"""Render the manuscript recommendation-variant sensitivity figures.

Only the five matched conditions at alpha=q=.05 and p=.1 are displayed.
The weighted-policy noise factor does not redefine the ranked reference arms.
"""

from __future__ import annotations

import argparse
import inspect
import string
from dataclasses import dataclass
from pathlib import Path

import matplotlib

from common.io.references import resolve_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter, ScalarFormatter

from common.experiments.lifecycle import session_lock
from common.experiments.plans import freeze_manifest
from common.io.json import atomic_json, sha
from common.io.paths import reject_output_overlap
from common.plotting import setup_paper_params
from common.statistics import student_t_mean_interval
from common.storage.documents import DocumentStore, DocumentWriter
from ehk.analysis.storage import read_table, table_fingerprint, write_table
from experiments.paper.sensitivity.recommender_variants import design


@dataclass(frozen=True)
class Condition:
    epsilon: float
    history: int
    color: str
    linestyle: str
    marker: str

    @property
    def label(self):
        return rf"$\epsilon={self.epsilon:.2f},\ k_h={self.history}$"


CONDITIONS = (
    Condition(0.35, 0, "#9467BD", "--", "v"),
    Condition(0.45, 0, "#0072B2", "-", "o"),
    Condition(0.55, 0, "#707070", "-.", "^"),
    Condition(0.45, 2, "#D55E00", "-", "s"),
    Condition(0.45, 6, "#009E73", "-", "D"),
)


@dataclass(frozen=True)
class Family:
    key: str
    title: str
    arms: tuple[str, ...]


FAMILIES = (
    Family(
        "opinion_noise0",
        "Opinion weighted, score noise $\\sigma=0$",
        ("Random", *(f"OpinionRandomZeta{z}Noise0" for z in design.ZETAS), "Opinion", "OpinionM9"),
    ),
    Family(
        "opinion_noise01",
        "Opinion weighted, score noise $\\sigma=0.1$",
        ("Random", *(f"OpinionRandomZeta{z}Noise0.1" for z in design.ZETAS), "Opinion", "OpinionM9"),
    ),
    Family(
        "structure",
        "Structure weighted",
        ("Random", *(f"StructureRandomZeta{z}" for z in design.ZETAS), "Structure", "StructureM9"),
    ),
)
METRICS = (
    ("I_w", r"Pathway $I_w$"),
    ("end_separation", r"Endpoint separation $P(T)$"),
    ("formation_auc", r"Formation AUC of $I_s$"),
    ("closed_triads", "Closed triads"),
)
LEVEL_LABELS = ("Random", "1", "4", "16", "Ranked", "M9")
PEAK_COLORS = ("tab:blue", "tab:orange", "tab:green")
PEAK_LABELS = ("1 peak", "2 peaks", r"$\geq 3$ peaks")
METRIC_STEM = "recommender_variants_metrics"
PEAK_STEM = "recommender_variants_terminal_peaks"


def _cell(data, condition, arm):
    return data[
        np.isclose(data.epsilon, condition.epsilon, rtol=0, atol=1e-12)
        & (data.history == condition.history)
        & (data.arm == arm)
    ]


def validate_plot_data(data):
    """Reject partial/mixed cohorts rather than silently plotting fewer seeds."""
    required = {"task_id", "seed", "epsilon", "history", "arm", "opinion_peaks", *[name for name, _ in METRICS]}
    if not required <= set(data):
        raise ValueError(f"publication observations omit {sorted(required - set(data))}")
    if len(data) != 5 * 16 * 14 or data.duplicated(["task_id", "arm"]).any():
        raise ValueError("publication figures require exactly 80 tasks with 14 unique main arms each")
    if set(data.arm) != set(design.main_arms()):
        raise ValueError("publication figures require main arms, without local diagnostic controls")
    tasks = data[["task_id", "seed", "epsilon", "history"]].drop_duplicates()
    if len(tasks) != 80 or tasks.task_id.nunique() != 80 or not data.groupby("task_id").size().eq(14).all():
        raise ValueError("each matched task must identify one condition, one seed and all 14 main arms")
    for column, expected in (("influence", 0.05), ("rewiring", 0.05), ("repost", 0.1)):
        if column in data and not np.isclose(data[column], expected, rtol=0, atol=1e-12).all():
            raise ValueError("publication figures require alpha=q=.05 and p=.1")
    seeds = None
    for condition in CONDITIONS:
        for arm in design.main_arms():
            sample = _cell(data, condition, arm)
            if len(sample) != 16 or sample.seed.nunique() != 16:
                raise ValueError(f"expected 16 unique initialization seeds: {condition.label}, {arm}")
            current = frozenset(sample.seed)
            if seeds is not None and seeds != current:
                raise ValueError("all plotted conditions and arms must share the same initialization seeds")
            seeds = current
    values = data[[name for name, _ in METRICS]].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("publication metrics contain missing/nonfinite observations")
    peaks = data.opinion_peaks.to_numpy(float)
    if not np.isfinite(peaks).all() or np.any(peaks < 1) or np.any(peaks % 1):
        raise ValueError("terminal KDE peak counts must be positive integers")


def summarize(data):
    """Equal-weight initialization means/95% t intervals and peak proportions."""
    validate_plot_data(data)
    metrics, peaks = [], []
    for condition in CONDITIONS:
        for family in FAMILIES:
            for level, arm in enumerate(family.arms):
                sample = _cell(data, condition, arm)
                identity = dict(
                    epsilon=condition.epsilon,
                    history=condition.history,
                    family=family.key,
                    level=level,
                    arm=arm,
                    n=len(sample),
                )
                for metric, _ in METRICS:
                    interval = student_t_mean_interval(sample[metric])
                    metrics.append(
                        dict(**identity, metric=metric, mean=interval.mean, lower=interval.lo, upper=interval.hi)
                    )
                categories = np.minimum(sample.opinion_peaks.to_numpy(int), 3)
                for category in (1, 2, 3):
                    count = int(np.sum(categories == category))
                    peaks.append(dict(**identity, peak_category=category, count=count, proportion=count / len(sample)))
    return pd.DataFrame(metrics), pd.DataFrame(peaks)


def _style():
    setup_paper_params()
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "axes.linewidth": 0.9})


def _axes_style(ax, *, bottom):
    ax.set_xlim(-0.45, 5.45)
    ax.set_xticks(range(6), LEVEL_LABELS)
    ax.tick_params(axis="x", labelbottom=bottom, length=3, pad=3)
    ax.tick_params(axis="y", length=3, pad=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=".9", linewidth=0.6)
    for boundary in (0.5, 3.5):
        ax.axvline(boundary, color=".82", linewidth=0.7, zorder=0)
    if bottom:
        ax.set_xticklabels(LEVEL_LABELS, rotation=40, ha="right", rotation_mode="anchor")
        ax.text(2, -0.34, r"Weighted $\zeta$", ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=10)


def render_metrics(summary):
    """3 rows of policies, 4 columns of metrics, 5 matched condition series."""
    _style()
    fig, axes = plt.subplots(3, 4, figsize=(13.2, 8.4), sharex=True, sharey="col")
    fig.subplots_adjust(left=0.105, right=0.99, bottom=0.19, top=0.86, wspace=0.22, hspace=0.22)
    for row, family in enumerate(FAMILIES):
        for column, (metric, title) in enumerate(METRICS):
            ax = axes[row, column]
            for index, condition in enumerate(CONDITIONS):
                selected = summary[
                    (summary.family == family.key)
                    & (summary.metric == metric)
                    & np.isclose(summary.epsilon, condition.epsilon)
                    & (summary.history == condition.history)
                ].sort_values("level")
                # Small horizontal offsets reveal overlapping estimates at a category.
                x = selected.level.to_numpy(float) + (index - 2) * 0.055
                y = selected["mean"].to_numpy(float)
                error = np.array([y - selected.lower, selected.upper - y])
                ax.errorbar(
                    x,
                    y,
                    yerr=error,
                    fmt=condition.marker,
                    color=condition.color,
                    markersize=3.6,
                    markeredgewidth=0.7,
                    capsize=1.7,
                    elinewidth=0.8,
                    linewidth=1.25,
                    linestyle="none",
                    zorder=3,
                )
                # Keep the weighted family and the Ranked/M9 comparison in
                # separate segments; Random remains an independent reference.
                ax.plot(x[1:4], y[1:4], color=condition.color, linestyle=condition.linestyle, linewidth=1.35, zorder=2)
                ax.plot(x[4:6], y[4:6], color=condition.color, linestyle=condition.linestyle, linewidth=1.35, zorder=2)
            _axes_style(ax, bottom=row == 2)
            ax.text(
                0.015,
                1.025,
                f"({string.ascii_lowercase[row * 4 + column]})",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=11,
            )
            if row == 0:
                ax.set_title(title, pad=24)
            if column == 3:
                formatter = ScalarFormatter(useMathText=True)
                formatter.set_powerlimits((3, 3))
                ax.yaxis.set_major_formatter(formatter)
                # Keep the scale factor clear of the panel letter on the left.
                ax.yaxis.get_offset_text().set_x(1)
                ax.yaxis.get_offset_text().set_horizontalalignment("right")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    for row, label in enumerate(
        (
            "Opinion weighted\nscore noise $\\sigma=0$",
            "Opinion weighted\nscore noise $\\sigma=0.1$",
            "Structure weighted",
        )
    ):
        position = axes[row, 0].get_position()
        fig.text(0.015, (position.y0 + position.y1) / 2, label, rotation=90, ha="center", va="center", fontsize=12)
    handles = [
        Line2D(
            [], [], color=c.color, linestyle=c.linestyle, marker=c.marker, markersize=4, linewidth=1.4, label=c.label
        )
        for c in CONDITIONS
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.017),
        ncol=5,
        frameon=False,
        handlelength=2.6,
        columnspacing=1.5,
    )
    fig.text(
        0.54, 0.975, r"$\alpha=q=0.05,\ p=0.1$; 16 matched initialization seeds", ha="center", va="top", fontsize=11
    )
    return fig, axes


def render_terminal_peaks(summary):
    """5 condition rows by 3 policies; each bar is one 16-seed distribution."""
    _style()
    fig, axes = plt.subplots(5, 3, figsize=(12, 11.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.135, right=0.99, bottom=0.145, top=0.89, wspace=0.12, hspace=0.24)
    for row, condition in enumerate(CONDITIONS):
        for column, family in enumerate(FAMILIES):
            ax = axes[row, column]
            selected = summary[
                (summary.family == family.key)
                & np.isclose(summary.epsilon, condition.epsilon)
                & (summary.history == condition.history)
            ]
            bottom = np.zeros(6)
            for category, color in zip((1, 2, 3), PEAK_COLORS):
                values = selected[selected.peak_category == category].sort_values("level").proportion.to_numpy()
                ax.bar(
                    range(6),
                    values,
                    bottom=bottom,
                    width=0.67,
                    color=color,
                    edgecolor="white",
                    linewidth=0.45,
                    zorder=2,
                )
                bottom += values
            _axes_style(ax, bottom=row == 4)
            ax.set_ylim(0, 1)
            ax.set_yticks((0, 0.5, 1))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.text(
                0.015,
                1.025,
                f"({string.ascii_lowercase[row * 3 + column]})",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=11,
            )
            if row == 0:
                title = family.title.replace(", score noise ", "\nscore noise ")
                ax.set_title(title, pad=23)
            if column == 0:
                position = ax.get_position()
                fig.text(
                    0.018,
                    (position.y0 + position.y1) / 2,
                    condition.label,
                    ha="left",
                    va="center",
                    fontsize=12,
                    rotation=90,
                )
    fig.text(0.085, 0.515, "Terminal peak composition", rotation=90, ha="center", va="center", fontsize=12)
    fig.legend(
        handles=[Patch(facecolor=color, label=label) for color, label in zip(PEAK_COLORS, PEAK_LABELS)],
        loc="lower center",
        bbox_to_anchor=(0.56, 0.025),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.56,
        0.98,
        r"$\alpha=q=0.05,\ p=0.1$; 16 matched initialization seeds per bar",
        ha="center",
        va="top",
        fontsize=11,
    )
    return fig, axes


REFERENCE_NOTE = (
    "Random is a shared uniform reference. Ranked and M9 use the main arms "
    "(noise 0.1), shared by the two opinion panels; weighted score noise does "
    "not specify ranked query-opinion noise. Structure-weighted score noise is inactive. "
    "In the metric figure, weighted zeta=1,4,16 form one connected segment, "
    "and Ranked and M9 form a separate connected pair. No line joins the "
    "weighted segment to Ranked/M9, and Random is shown independently. The seven local "
    "diagnostic arms are excluded. All arms retain their actual natural-stop or "
    "20,000-step endpoint."
)


def write_captions(output):
    common = (
        "All panels use alpha=q=0.05, p=0.1 and the same 16 initialization seeds. "
        "The five conditions vary epsilon to 0.35/0.45/0.55 at k_h=0, or k_h "
        "to 2/6 at epsilon=0.45; the sensitivity factors are not crossed. "
    )
    metrics = (
        "Recommendation implementation sensitivity. Rows: opinion-weighted score "
        "noise 0, opinion-weighted score noise 0.1, structure-weighted. Columns: "
        "canonical pathway I_w (including its endpoint complement), terminal "
        "separation P(T), formation AUC of canonical I_s over normalized time "
        "[0,1], and terminal closed directed triads. Markers are means and error "
        "bars are 95% Student t intervals across initial states, without clipping "
        "signed metrics or intervals. Epsilon=0.35 and 0.55 use dashed and dash-dot "
        "lines; epsilon=0.45 at the three history values uses colored solid lines. "
        "Small horizontal offsets expose overlapping estimates. Formation time t_a "
        "is the first I_s crossing max(0.98 I_s(T),0.75), linearly interpolated "
        "and truncated to an integer step, or T if absent. AUC integrates the "
        "piecewise-linear canonical adaptive I_s curve against t/t_a from 0 to 1. "
        "The I_s AUC grid and closed-triad counting convention are recorded in "
        "render_manifest.json. "
    )
    peaks = (
        "Terminal opinion peak composition. Rows are the five epsilon/history "
        "conditions; columns are opinion-weighted score noise 0, opinion-weighted "
        "score noise 0.1, and structure-weighted. Each 100% bar counts final KDE "
        "opinion peak categories 1, 2, and >=3 across 16 initial states, with "
        "equal weight per initial state. The peak categories and blue/orange/green "
        "palette follow manuscript Figure 4a. These bars pool pathways at the "
        "fixed repost probability p=0.1; no I_w threshold or confidence-component "
        "classification defines the peak categories. "
    )
    for stem, description in ((METRIC_STEM, metrics), (PEAK_STEM, peaks)):
        (output / f"{stem}_caption.txt").write_text(description + common + REFERENCE_NOTE + "\n", encoding="utf-8")


def _render(preparation, metrics, output, *, import_json_manifest=None):
    from experiments.paper.sensitivity.recommender_variants.publication_data import (
        import_json_cache,
        load_publication_data,
    )

    preparation, metrics = (resolve_path(p, base=Path.cwd()) for p in (preparation, metrics))
    output = Path(output).resolve()
    reject_output_overlap(output, (preparation, metrics))
    output.mkdir(parents=True, exist_ok=True)
    if import_json_manifest is not None:
        import_json_cache(preparation, metrics, output / "data", Path(import_json_manifest))
    data, provenance = load_publication_data(preparation, metrics, output / "data")
    summary, peaks = summarize(data)
    scientific_inputs = dict(
        schema=1,
        conditions=[dict(epsilon=c.epsilon, history=c.history) for c in CONDITIONS],
        source={
            name: provenance[name]
            for name in (
                "plan_fingerprint",
                "preparation_sha256",
                "comparison_sha256",
                "collection_sha256",
                "report_sha256",
                "bundle_manifest_sha256",
                "numerical_implementation_fingerprint",
                "cache_generation_fingerprint",
            )
        },
        interval="95% Student t across 16 initialization seeds",
    )
    freeze_manifest(output / "publication_inputs.json", scientific_inputs)
    tables = {"observations.csv.gz": data, "metric_summary.csv.gz": summary, "terminal_peak_proportions.csv.gz": peaks}
    # Reuse the common transactional writer and canonical table index. CSVs
    # are exports; figures read back the committed SQLite tables below.
    with DocumentWriter(output / "analysis.sqlite") as writer:
        writer.put("recommender_publication", "render", dict(schema=2, state="running", inputs=scientific_inputs))
        for name, frame in tables.items():
            write_table(output, name, frame, writer=writer)
        writer.put("recommender_publication", "inputs", scientific_inputs)
        writer.put("recommender_publication", "source", provenance)
        writer.seal()
    table_hashes = {name: table_fingerprint(output, name) for name in tables}
    data, summary, peaks = (read_table(output, name) for name in tables)
    validate_plot_data(data)
    for name, frame in zip(tables, (data, summary, peaks)):
        frame.to_csv(output / name.removesuffix(".gz"), index=False)
    for stem, (fig, _) in ((METRIC_STEM, render_metrics(summary)), (PEAK_STEM, render_terminal_peaks(peaks))):
        for extension in ("pdf", "png", "svg"):
            fig.savefig(output / f"{stem}.{extension}", dpi=300, bbox_inches="tight", pad_inches=0.07)
        plt.close(fig)
    write_captions(output)
    manifest = dict(
        schema=2,
        state="complete",
        observations=len(data),
        source=provenance,
        conditions=[dict(epsilon=c.epsilon, history=c.history) for c in CONDITIONS],
        interval="95% Student t across 16 initialization seeds",
        references=REFERENCE_NOTE,
        renderer_sha256=sha(Path(__file__)),
        renderer_dependencies={
            "statistics": sha(Path(inspect.getfile(student_t_mean_interval))),
            "design": sha(Path(design.__file__)),
            "paper_style": sha(Path(inspect.getfile(setup_paper_params))),
        },
        data_reader_sha256=sha(Path(__file__).with_name("publication_data.py")),
        sqlite_tables=table_hashes,
        data_cache=dict(path="data/analysis.sqlite", sha256=sha(output / "data/analysis.sqlite")),
        files={
            p.name: sha(p)
            for p in sorted(output.iterdir())
            if p.is_file()
            and p.name not in ("render_manifest.json", "analysis.sqlite", "session.lock")
            and p.suffix not in (".sqlite-wal", ".sqlite-shm")
        },
    )
    # The receipt excludes its own database hash; the portable outer manifest
    # authenticates the sealed database, avoiding a self-referential digest.
    with DocumentStore(output / "analysis.sqlite") as store:
        store.put("recommender_publication", "render", manifest)
        store.seal()
    manifest["files"]["analysis.sqlite"] = sha(output / "analysis.sqlite")
    atomic_json(output / "render_manifest.json", manifest)
    return manifest


def render(preparation, metrics, output, *, import_json_manifest=None):
    preparation, metrics = (resolve_path(p, base=Path.cwd()) for p in (preparation, metrics))
    output = Path(output).resolve()
    reject_output_overlap(output, (preparation, metrics))
    with session_lock(output):
        return _render(preparation, metrics, output, import_json_manifest=import_json_manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preparation", type=Path, required=True, help="Authenticated frozen canonical metric preparation"
    )
    parser.add_argument(
        "--metrics", type=Path, required=True, help="Complete canonical metric output with alignment/ and report/"
    )
    parser.add_argument("--output", type=Path, required=True, help="Separate external figure and cache destination")
    parser.add_argument(
        "--import-json-cache",
        type=Path,
        metavar="LEGACY_RENDER_MANIFEST",
        help="Explicitly promote the first-pass cache into SQLite after source verification; never an automatic fallback",
    )
    args = parser.parse_args(argv)
    manifest = render(args.preparation, args.metrics, args.output, import_json_manifest=args.import_json_cache)
    print(
        f"Rendered two publication figures from {manifest['observations']} authenticated main-arm paths: {args.output}"
    )


if __name__ == "__main__":
    main()
