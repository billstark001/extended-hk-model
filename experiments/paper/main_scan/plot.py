"""Render original-scan heatmaps with an explicit retained-post history scope."""

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.ticker import Formatter, FuncFormatter
from numpy.typing import NDArray

from common.io.references import portable_path
from common.plotting import plt_figure, plt_save_and_close, setup_paper_params
from ehk.analysis.locations import resolve_statistics_databases
from ehk.analysis.records import ScenarioStatistics
from ehk.analysis.selection import read_statistics, select_statistics
from experiments.paper.main_scan import design as cfg
from experiments.paper.mechanisms.network_structure.grouped_summary import HISTORY_SCOPES, history_in_scope
from experiments.paper.paths import MAIN_SCAN_OUTPUT


@dataclass(frozen=True, slots=True)
class ColorScale:
    cmap: str
    limits: tuple[float, float]
    ticks: tuple[float, ...]
    decimals: int = 1


IW_SCALE = ColorScale("RdYlBu_r", (0.0, 1.0), (0.0, 0.2, 0.4, 0.6, 0.8, 1.0))
IW_DIFFERENCE_SCALE = ColorScale("RdBu_r", (-0.6, 0.6), (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6))
TV_SCALE = ColorScale("YlGnBu", (0.5, 2.0), (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0))
TV_DIFFERENCE_SCALE = ColorScale(
    "RdBu_r", (-1.0, 1.0), (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0), decimals=2
)
ACTIVE_STEP_SCALE = ColorScale("YlGnBu", (1.0, 5.0), (1.0, 2.0, 3.0, 4.0, 5.0))


def paper_colormap(scale: ColorScale):
    """Match the 256 RGB colors embedded in the manuscript's original PDF.

    That PDF rounds to 8-bit RGB. An infinitesimal upward adjustment keeps
    both rounding PDF backends and truncating PNG backends on those bytes.
    """
    from matplotlib import colormaps

    rgba = colormaps[scale.cmap](np.arange(256))
    rgba[:, :3] = np.minimum(np.nextafter(np.rint(rgba[:, :3] * 255) / 255, 1.0), 1.0)
    return ListedColormap(rgba, name=scale.cmap)


def paper_tick_formatter(scale: ColorScale):
    return FuncFormatter(lambda value, position: Formatter.fix_minus(f"{value:.{scale.decimals}f}"))


@dataclass(frozen=True, slots=True)
class HeatmapMetric:
    measure: Callable[[ScenarioStatistics], float]
    label: str
    color_scale: ColorScale
    difference_scale: ColorScale | None = None
    peaks: int | None = None


@dataclass(frozen=True, slots=True)
class HeatmapData:
    metric: HeatmapMetric
    structure_mean: NDArray[np.float64]
    structure_std: NDArray[np.float64]
    opinion_mean: NDArray[np.float64]
    opinion_std: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class CaptionGroup:
    label: str
    count: int
    scale: ColorScale
    below_scale: int
    above_scale: int


@dataclass(frozen=True, slots=True)
class HeatmapCaption:
    analysis_ids: tuple[str, ...]
    origin_counts: tuple[tuple[str, int], ...]
    available_completed: int
    history_scope: str
    scope_origin_counts: tuple[tuple[str, int], ...]
    history_counts: tuple[tuple[str, int, int], ...]
    groups: tuple[CaptionGroup, ...]
    databases: tuple[Path, ...]

    def write(self, path: Path):
        lines = [
            "Original-scan heatmaps from the selected completed trajectories.",
            "analysis_ids: " + ", ".join(self.analysis_ids),
            *[
                f"statistics_database (caption-relative): {portable_path(database, base=path.parent)}"
                for database in self.databases
            ],
            "origins: " + ", ".join(origin for origin, _ in self.origin_counts),
            f"Available completed trajectories in the selected snapshot: n={self.available_completed}.",
            *[
                f"source {origin}: snapshot n={count}; selected history scope n={dict(self.scope_origin_counts).get(origin, 0)}."
                for origin, count in self.origin_counts
            ],
            f"history_scope: {self.history_scope}; "
            + (
                "StructureM9 k=0; OpinionM9 pooled over k=0,2,6."
                if self.history_scope == "original-design"
                else "StructureM9 k=0; OpinionM9 k=0."
            ),
            *[
                f"History composition: {policy}, k={history}: n={count}."
                for policy, history, count in self.history_counts
            ],
            *[
                f"{group.label}: n={group.count}; fixed {group.scale.cmap} scale {group.scale.limits}; "
                f"individual values below/above this scale: {group.below_scale}/{group.above_scale}."
                for group in self.groups
            ],
            "Counts refer to finite observations after each metric's filters; these counts do not imply a complete scan.",
            "Each heatmap cell gives equal weight to its matching finite trajectories; history levels are not reweighted to equal shares. Cells without matching finite values are blank, not zero.",
            "Difference panels, where present, show opinion minus structure only where both cells have observations.",
            "These are descriptive means of the selected design ensembles, not paired effects or evidence of common initial states or random-number streams.",
            "Color maps, limits and ticks follow the existing paper figures. Values beyond a displayed color scale saturate at its endpoints; the underlying values remain unchanged.",
            "For the TV(I_p) panels, TV is the observed sum of absolute successive changes in I_p; #P=1 denotes one final opinion peak.",
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


rw_rev_dict = {value: index for index, value in enumerate(cfg.REWIRING_AXIS)}
dc_rev_dict = {value: index for index, value in enumerate(cfg.INFLUENCE_AXIS)}
RETWEET_GROUPS = ((0.0, "StructureM9"), (0.0, "OpinionM9"), (0.5, "StructureM9"), (0.5, "OpinionM9"))


def _create_evaluator(full_data_selector: Iterable[ScenarioStatistics]):
    cells: list[list[list[ScenarioStatistics]]] = [[[] for _ in cfg.INFLUENCE_AXIS] for _ in cfg.REWIRING_AXIS]
    for datum in full_data_selector:
        cells[rw_rev_dict[datum.rewiring]][dc_rev_dict[datum.decay]].append(datum)

    def evaluate(measure: Callable[[ScenarioStatistics], float]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        means = np.full((len(cfg.REWIRING_AXIS), len(cfg.INFLUENCE_AXIS)), np.nan)
        deviations = np.full_like(means, np.nan)
        for row_index, row in enumerate(cells):
            for column_index, cell in enumerate(row):
                values = np.asarray([measure(record) for record in cell], dtype=float)
                values = values[np.isfinite(values)]
                if values.size:
                    means[row_index, column_index] = values.mean()
                    deviations[row_index, column_index] = values.std()
        return means, deviations

    return evaluate


def _heatmap_rows(
    session: Iterable[ScenarioStatistics],
    rs_key: str,
    opinion_peak_count: int | None = None,
    *,
    history_scope: str = "original-design",
):
    if history_scope not in HISTORY_SCOPES:
        raise ValueError(f"unknown history scope: {history_scope}")
    return select_statistics(
        session,
        *((lambda row: row.last_opinion_peak_count == opinion_peak_count,) if opinion_peak_count is not None else ()),
        lambda row: row.name.startswith("s_grad"),
        lambda row: row.recsys_type == rs_key,
        lambda row: history_in_scope(row.recsys_type, row.post_retain_count, history_scope),
        lambda row: row.pathway_integral is not None,
    )


def create_heatmap_evaluator(
    session: Iterable[ScenarioStatistics],
    rs_key: str,
    opinion_peak_count: int | None = None,
    *,
    history_scope: str = "original-design",
):
    return _create_evaluator(_heatmap_rows(session, rs_key, opinion_peak_count, history_scope=history_scope))


def _retweet_rows(
    session: Iterable[ScenarioStatistics],
    retweet_rate: float,
    rs_key: str | None = None,
    *,
    history_scope: str = "original-design",
):
    if history_scope not in HISTORY_SCOPES:
        raise ValueError(f"unknown history scope: {history_scope}")
    return select_statistics(
        session,
        lambda row: row.name.startswith("s_grad"),
        *((lambda row: row.recsys_type == rs_key,) if rs_key else ()),
        lambda row: row.repost_rate == retweet_rate,
        lambda row: history_in_scope(row.recsys_type, row.post_retain_count, history_scope),
        lambda row: row.pathway_integral is not None,
    )


def create_heatmap_evaluator_retweet(
    session: Iterable[ScenarioStatistics],
    retweet_rate: float,
    rs_key: str | None = None,
    *,
    history_scope: str = "original-design",
):
    return _create_evaluator(_retweet_rows(session, retweet_rate, rs_key, history_scope=history_scope))


def write_heatmap_caption(
    path: Path,
    session: Sequence[ScenarioStatistics],
    metrics: Sequence[HeatmapMetric],
    *,
    by_retweet=False,
    history_scope: str = "original-design",
    databases: tuple[Path, ...] = (),
):
    if not session:
        raise ValueError("cannot caption an empty statistics snapshot")
    groups = []
    for metric in metrics:
        if by_retweet:
            selections = (
                (f"{strategy}, p={repost:g}", _retweet_rows(session, repost, strategy, history_scope=history_scope))
                for repost, strategy in RETWEET_GROUPS
            )
        else:
            selections = (
                (strategy, _heatmap_rows(session, strategy, metric.peaks, history_scope=history_scope))
                for strategy in ("StructureM9", "OpinionM9")
            )
        for label, rows in selections:
            values = np.asarray([metric.measure(row) for row in rows], dtype=float)
            values = values[np.isfinite(values)]
            lower, upper = metric.color_scale.limits
            groups.append(
                CaptionGroup(
                    f"{metric.label} ({label})",
                    int(values.size),
                    metric.color_scale,
                    int(np.count_nonzero(values < lower)),
                    int(np.count_nonzero(values > upper)),
                )
            )
    scoped = [
        row
        for row in session
        if row.name.startswith("s_grad") and history_in_scope(row.recsys_type, row.post_retain_count, history_scope)
    ]
    origins = Counter(row.origin for row in session)
    scope_origins = Counter(row.origin for row in scoped)
    histories = Counter((row.recsys_type, row.post_retain_count) for row in scoped)
    HeatmapCaption(
        tuple(sorted({row.analysis_id for row in session})),
        tuple(sorted(origins.items())),
        len(session),
        history_scope,
        tuple(sorted(scope_origins.items())),
        tuple((policy, history, count) for (policy, history), count in sorted(histories.items())),
        tuple(groups),
        databases,
    ).write(path)


def _plot_single_heatmap(ax, data_mean, data_std, title, scale: ColorScale, with_std=True):
    im = ax.imshow(data_mean, cmap=paper_colormap(scale), vmin=scale.limits[0], vmax=scale.limits[1])
    ax.set_title(title, loc="left")
    if with_std:
        for i, row in enumerate(data_std):
            for j, value in enumerate(row):
                if np.isfinite(value):
                    ax.scatter(
                        j, i, s=value * 1000, facecolors="none", edgecolors="midnightblue", linewidths=2, alpha=0.6
                    )
    return im


def _setup_heatmap_axes(axes: Sequence[Axes], *, n_rows: int, n_columns: int):
    for index, axis in enumerate(axes):
        axis.invert_yaxis()
        axis.set_xticks(np.arange(len(cfg.INFLUENCE_AXIS)))
        axis.set_yticks(np.arange(len(cfg.REWIRING_AXIS)))
        if index // n_columns == n_rows - 1:
            axis.set_xlabel(r"influence ($\alpha$)")
            axis.set_xticklabels(cfg.INFLUENCE_AXIS, rotation=90)
        else:
            axis.set_xticklabels([])
        if index % n_columns == 0:
            axis.set_ylabel(r"rewiring ($q$)")
            axis.set_yticklabels(cfg.REWIRING_AXIS)
        else:
            axis.set_yticklabels([])


def plot_combined_heatmaps(
    session: Sequence[ScenarioStatistics],
    metrics: Sequence[HeatmapMetric],
    *,
    with_diff=True,
    with_std=True,
    history_scope: str = "original-design",
    right_panel: Callable[[Axes], None] | None = None,
):
    if not metrics:
        raise ValueError("at least one heatmap metric is required")
    if with_diff and any(metric.difference_scale is None for metric in metrics):
        raise ValueError("difference heatmaps require an explicit color scale")
    all_data: list[HeatmapData] = []
    for metric in metrics:
        mean_st, std_st = create_heatmap_evaluator(session, "StructureM9", metric.peaks, history_scope=history_scope)(
            metric.measure
        )
        mean_op, std_op = create_heatmap_evaluator(session, "OpinionM9", metric.peaks, history_scope=history_scope)(
            metric.measure
        )
        all_data.append(HeatmapData(metric, mean_st, std_st, mean_op, std_op))

    n_columns = 3 if with_diff else 2
    if right_panel is None:
        fig, axes_orig = plt_figure(n_row=len(metrics), n_col=n_columns, hw_ratio=1, constrained_layout=False)
        axes = np.asarray(axes_orig).ravel().tolist()
    else:
        import matplotlib.pyplot as plt

        # Physical panel sizes avoid the excess whitespace and unequal shrinking
        # produced by an aspect-constrained heatmap grid plus a spanning axis.
        map_side, row_gap, column_pitch = 2.35, 0.65, 2.95
        bottom, top, left = 0.75, 0.45, 0.65
        right_side = 3.6
        left_height = len(metrics) * map_side + (len(metrics) - 1) * row_gap
        content_height = max(left_height, right_side)
        height = bottom + content_height + top
        right_x = left + (n_columns - 1) * column_pitch + map_side + 1.3
        width = right_x + right_side + 0.2
        fig = plt.figure(figsize=(width, height))
        axes, colorbar_axes = [], []
        for i in range(len(metrics)):
            y = bottom + (content_height - left_height) / 2 + (len(metrics) - 1 - i) * (map_side + row_gap)
            for j in range(n_columns):
                x = left + j * column_pitch
                axes.append(fig.add_axes([x / width, y / height, map_side / width, map_side / height]))
                colorbar_axes.append(
                    fig.add_axes(
                        [
                            (x + map_side + map_side * 0.04 / 0.914) / width,
                            y / height,
                            (map_side / 20) / width,
                            map_side / height,
                        ]
                    )
                )

    def add_colorbar(image, axis, index, scale):
        if right_panel is None:
            fig.colorbar(
                image, ax=axis, ticks=scale.ticks, format=paper_tick_formatter(scale), fraction=0.046, pad=0.04
            )
        else:
            bar = fig.colorbar(image, cax=colorbar_axes[index], ticks=scale.ticks, format=paper_tick_formatter(scale))
            bar.ax.tick_params(labelsize=11.5)

    for metric_index, data in enumerate(all_data):
        base_index = metric_index * n_columns
        for offset, (mean, std, strategy) in enumerate(
            ((data.structure_mean, data.structure_std, "structure"), (data.opinion_mean, data.opinion_std, "opinion"))
        ):
            axis = axes[base_index + offset]
            label = chr(ord("a") + base_index + offset)
            display_strategy = (
                strategy
                if metric_index == 0 or right_panel is None
                else {"structure": "St.", "opinion": "Op."}[strategy]
            )
            image = _plot_single_heatmap(
                axis,
                mean,
                std,
                f"({label}) {data.metric.label} ({display_strategy})",
                data.metric.color_scale,
                with_std,
            )
            add_colorbar(image, axis, base_index + offset, data.metric.color_scale)
        if with_diff:
            difference = data.opinion_mean - data.structure_mean
            scale = data.metric.difference_scale
            assert scale is not None
            axis = axes[base_index + 2]
            label = chr(ord("a") + base_index + 2)
            title = (
                f"({label}) opinion - structure"
                if right_panel is not None
                else f"({label}) difference (opinion - structure)"
            )
            image = _plot_single_heatmap(axis, difference, np.zeros_like(difference), title, scale, False)
            add_colorbar(image, axis, base_index + 2, scale)
    _setup_heatmap_axes(axes, n_rows=len(metrics), n_columns=n_columns)
    if right_panel is not None:
        for axis in axes:
            axis.tick_params(labelsize=12)
            axis.xaxis.label.set_size(14)
            axis.yaxis.label.set_size(14)
            axis.set_title(axis.get_title(loc="left"), loc="left", fontsize=14)
        right_axis = fig.add_axes(
            [
                right_x / width,
                (bottom + (content_height - right_side) / 2) / height,
                right_side / width,
                right_side / height,
            ]
        )
        right_axis.set_box_aspect(1)
        right_panel(right_axis)
    else:
        fig.tight_layout()
    return fig


def plot_heatmap_by_retweet(
    session: Sequence[ScenarioStatistics], metric: HeatmapMetric, *, history_scope: str = "original-design"
):
    statistics = [
        create_heatmap_evaluator_retweet(session, repost, strategy, history_scope=history_scope)(metric.measure)
        for repost, strategy in RETWEET_GROUPS
    ]
    fig, axes = plt_figure(n_row=1, n_col=len(RETWEET_GROUPS), hw_ratio=1, constrained_layout=False)
    for index, (axis, (mean, std), (repost, strategy)) in enumerate(zip(axes, statistics, RETWEET_GROUPS)):
        label = chr(ord("a") + index)
        short_strategy = "St." if strategy == "StructureM9" else "Op."
        image = _plot_single_heatmap(
            axis, mean, std, f"({label}) {metric.label} ({short_strategy}, p={repost:g})", metric.color_scale, False
        )
        fig.colorbar(image, ax=axis, ticks=metric.color_scale.ticks, fraction=0.046, pad=0.04)
    _setup_heatmap_axes(axes, n_rows=1, n_columns=len(RETWEET_GROUPS))
    fig.tight_layout()
    return fig


def _format_summary(label: str, values: Iterable[float]) -> str:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if not array.size:
        return f"{label}: n=0; no matching finite observations"
    return (
        f"{label}: n={array.size}, mean={array.mean():.4f}, std={array.std():.4f}, "
        f"min={array.min():.4f}, max={array.max():.4f}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database", type=Path, action="append", help="Statistics SQLite input; repeat to read multiple databases."
    )
    parser.add_argument("--origin", action="append", help="Source origin; repeat to explicitly pool sources.")
    parser.add_argument(
        "--analysis-id", action="append", help="Analysis revision to include; repeat to select multiple revisions."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=MAIN_SCAN_OUTPUT.resolve(),
        help="Output root; figures use figures/, or zero/figures/ for the auxiliary scope.",
    )
    parser.add_argument(
        "--history-scope",
        choices=HISTORY_SCOPES,
        default="original-design",
        help="Original design by default; zero restricts both algorithms to k=0.",
    )
    args = parser.parse_args(argv)
    databases = resolve_statistics_databases(args.database)
    setup_paper_params()
    session = read_statistics(
        databases, mode="gradation", origins=tuple(args.origin) if args.origin else None, analysis_id=args.analysis_id
    )
    output = args.output / "zero" if args.history_scope == "zero" else args.output
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    def pathway(row: ScenarioStatistics) -> float:
        assert row.pathway_integral is not None
        return row.pathway_integral

    def total_variation(row: ScenarioStatistics) -> float:
        assert row.p_backdrop is not None
        return row.p_backdrop

    def active_step(row: ScenarioStatistics) -> float:
        assert row.active_step is not None
        return float(np.log10(max(row.active_step, 1)))

    metrics = [
        HeatmapMetric(pathway, "$I_w$", IW_SCALE, IW_DIFFERENCE_SCALE),
        HeatmapMetric(total_variation, r"TV($I_p$), #P=1", TV_SCALE, TV_DIFFERENCE_SCALE, peaks=1),
    ]
    plt_save_and_close(
        plot_combined_heatmaps(session, metrics, with_std=False, history_scope=args.history_scope),
        str(figure_dir / "grad_and_pol_trad_index"),
    )
    write_heatmap_caption(
        figure_dir / "grad_and_pol_trad_index_caption.txt",
        session,
        metrics,
        history_scope=args.history_scope,
        databases=databases,
    )

    summaries = []
    for strategy, label in (("OpinionM9", "p_index_op"), ("StructureM9", "p_index_st")):
        rows = _heatmap_rows(session, strategy, 1, history_scope=args.history_scope)
        summaries.append(
            _format_summary(label, (row.p_index[-1] for row in rows if row.p_index is not None and row.p_index.size))
        )
    for summary in summaries:
        print(summary)
    (figure_dir / "p_backdrop_stats.txt").write_text("\n".join(summaries) + "\n", encoding="utf-8")
    active_metric = HeatmapMetric(active_step, r"$\log_{10}(t_a)$", ACTIVE_STEP_SCALE)
    plt_save_and_close(
        plot_heatmap_by_retweet(session, active_metric, history_scope=args.history_scope),
        str(figure_dir / "p_active_step"),
    )
    write_heatmap_caption(
        figure_dir / "p_active_step_caption.txt",
        session,
        [active_metric],
        by_retweet=True,
        history_scope=args.history_scope,
        databases=databases,
    )


if __name__ == "__main__":
    main()
