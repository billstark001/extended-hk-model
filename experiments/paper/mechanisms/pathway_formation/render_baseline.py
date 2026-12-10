"""Publication layout for the two saved Figure 1 pathways."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, to_rgb
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from common.plotting import setup_paper_params
from experiments.paper.mechanisms.pathway_formation.baseline_display import (
    PositiveActivity,
    mass_aligned_positions,
    positive_activity,
)

if TYPE_CHECKING:
    from ehk.micro.activity import ActivityData
    from experiments.paper.mechanisms.pathway_formation.baseline_data import CaseData

FIGURE_WIDTH = 0.95 * (8.5 - 4 / 2.54)
FIGURE_HEIGHT = 2.8
ACTIVITY_YMIN = 1e-6
ACTIVITY_LINSCALE = 0.2
SMOOTH_HALF_WINDOW = 15
TOP, BOTTOM, ROW_HEIGHT = 0.585, 0.15, 0.335
INDEX_COLORS = {"I_p": "#7452a4", "I_h": "#22816c", "I_s": "#d28b24"}
INDEX_MARKERS = {"I_p": "o", "I_h": "s", "I_s": "^"}
RATE_COLORS = {"R": "#22816c", "V": "#7452a4"}
PATH_COLORS = ("#2868a4", "#b54d50")


@contextmanager
def figure_style():
    """Apply Figure 1 styling without changing other figures' Matplotlib defaults."""
    with plt.rc_context():
        setup_paper_params()
        plt.rcParams.update(
            {
                "font.size": 7.1,
                "axes.labelsize": 7.1,
                "axes.titlesize": 7.5,
                "axes.linewidth": 0.5,
                "xtick.labelsize": 6.3,
                "ytick.labelsize": 6.3,
                "xtick.major.width": 0.5,
                "ytick.major.width": 0.5,
                "xtick.major.size": 2.0,
                "ytick.major.size": 2.0,
                "legend.fontsize": 6.1,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "savefig.bbox": None,
                "savefig.facecolor": "white",
            }
        )
        yield


def _network_rows(figure, cases):
    positions, alignment = [], []
    for case in cases:
        row, records = [], []
        for snapshot in case.snapshots:
            xy, record = mass_aligned_positions(snapshot.positions, snapshot.opinions)
            row.append(xy)
            records.append({"step": snapshot.step, **record})
        positions.append(row)
        alignment.append({"name": case.name, "snapshots": records})
    radii = [max(float(np.abs(positions[row][column][:, 0]).max()) for row in range(2)) * 1.06 for column in range(4)]
    yhalf, gap, available, minimum = 1.06, 0.08, 2.20, 0.22
    lower, upper = 0.0, 1 / (2 * yhalf)
    for _ in range(60):
        scale = (lower + upper) / 2
        if sum(max(minimum, 2 * radius * scale) for radius in radii) + 3 * gap <= available:
            lower = scale
        else:
            upper = scale
    scale = lower
    widths = [max(minimum, 2 * radius * scale) for radius in radii]
    centers, left = [], 0.04
    for width in widths:
        centers.append(left + width / 2)
        left += width + gap
    height = 2 * yhalf * scale
    for case, row, prefix, bottom in zip(cases, positions, ("a", "b"), (TOP, BOTTOM)):
        center_y = (bottom + ROW_HEIGHT / 2) * FIGURE_HEIGHT
        for column, snapshot in enumerate(case.snapshots):
            width = 2 * radii[column] * scale
            panel = f"{prefix}{column + 1}"
            axis = figure.add_axes(
                [
                    (centers[column] - width / 2) / FIGURE_WIDTH,
                    (center_y - height / 2) / FIGURE_HEIGHT,
                    width / FIGURE_WIDTH,
                    height / FIGURE_HEIGHT,
                ],
                label=panel,
            )
            xy = row[column]
            axis.add_collection(
                LineCollection(
                    xy[snapshot.edges], colors="#465365", linewidths=0.105, alpha=0.11, rasterized=True, zorder=1
                )
            )
            axis.scatter(
                xy[:, 0],
                xy[:, 1],
                s=1.75,
                c=snapshot.opinions,
                cmap="coolwarm",
                norm=Normalize(-1, 1),
                linewidths=0,
                rasterized=True,
                zorder=2,
            )
            axis.set(xlim=(-radii[column], radii[column]), ylim=(-yhalf, yhalf), aspect="equal")
            axis.set_axis_off()
            figure.text(
                centers[column] / FIGURE_WIDTH,
                (center_y + height / 2 + 0.055) / FIGURE_HEIGHT,
                f"({panel})",
                fontsize=7.2,
                ha="center",
            )
    cax = figure.add_axes(
        [0.10 / FIGURE_WIDTH, 0.30 / FIGURE_HEIGHT, 1.95 / FIGURE_WIDTH, 0.045 / FIGURE_HEIGHT],
        label="opinion-colorbar",
    )
    colorbar = figure.colorbar(
        ScalarMappable(norm=Normalize(-1, 1), cmap="coolwarm"), cax=cax, orientation="horizontal", ticks=[-1, 0, 1]
    )
    colorbar.ax.tick_params(labelsize=6.1, length=1.5, width=0.4, pad=1)
    colorbar.ax.text(1.035, 0.5, "$x$", transform=colorbar.ax.transAxes, fontsize=7, va="center")
    colorbar.outline.set_linewidth(0.4)
    figure.text(0.045 / FIGURE_WIDTH, 0.06 / FIGURE_HEIGHT, "$t_n$", fontsize=7, ha="left")
    for center, snapshot in zip(centers, cases[0].snapshots):
        figure.text(
            center / FIGURE_WIDTH, 0.06 / FIGURE_HEIGHT, f"${snapshot.normalized_time:g}$", ha="center", fontsize=6.5
        )
    return {
        "alignment": alignment,
        "column_centers_inches": centers,
        "column_widths_inches": widths,
        "row_height_inches": height,
        "gap_inches": gap,
        "normalized_times": [snap.normalized_time for snap in cases[0].snapshots],
    }


def _sample_curve(axis, curve: PositiveActivity, step):
    segment = "solid" if curve.first_zero is None or step < curve.first_zero else "smooth"
    times, values = getattr(curve, segment + "_t"), getattr(curve, segment + "_y")
    if not len(times) or step < times[0] or step > times[-1]:
        return None, "outside positive-time support"
    exact = np.flatnonzero(times == step)
    if len(exact):
        return float(values[exact[0]]), "exact displayed sample"
    transform = axis.xaxis.get_transform()
    value = np.exp(np.interp(transform.transform([step])[0], transform.transform(times), np.log(values)))
    return float(value), "displayed-polyline interpolation"


def _snapshot_guides(axis, steps):
    for number, step in enumerate(steps, 1):
        axis.axvline(step, color="#727983", lw=0.35, ls=(0, (2, 2)), alpha=0.45, zorder=0)
        axis.text(
            step, 1.035, str(number), transform=axis.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.3
        )


def _activity(axis, case, activity: ActivityData, panel, *, top):
    axis.set_xscale("symlog", linthresh=1, linscale=ACTIVITY_LINSCALE, base=10)
    axis.set_yscale("log")
    axis.set(xlim=(0, 3300), ylim=(ACTIVITY_YMIN, 0.07))
    axis.xaxis.set_major_locator(FixedLocator([0, 10, 1000]))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_yticks([1e-6, 1e-4, 1e-2])
    axis.yaxis.set_minor_locator(NullLocator())
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.15, lw=0.35)
    axis.tick_params(labelsize=6.0, pad=1, length=1.7)
    if top:
        axis.tick_params(axis="x", bottom=False, labelbottom=False)
    axis.text(-0.12, 1.06, f"({panel})", transform=axis.transAxes, fontsize=8, va="bottom")
    markers, summaries = [], []
    for key, color in RATE_COLORS.items():
        values = getattr(activity, key)
        curve = positive_activity(values, half_window=SMOOTH_HALF_WINDOW)
        pale = tuple(0.55 * np.array(to_rgb(color)) + 0.45)
        axis.plot(curve.solid_t, curve.solid_y, color=color, lw=0.75, ls="-", gid=f"{key}-raw")
        axis.plot(curve.smooth_t, curve.smooth_y, color=pale, lw=0.8, ls="-", gid=f"{key}-positive-mean")
        summaries.append(
            {
                "quantity": key,
                "first_zero_t": curve.first_zero,
                "zero_observations": int(np.count_nonzero(values == 0)),
                "positive_observations": int(np.count_nonzero(values > 0)),
                "last_positive_t": int(np.flatnonzero(values > 0)[-1]) if np.any(values > 0) else None,
            }
        )
        for number, snapshot in enumerate(case.snapshots, 1):
            value, method = _sample_curve(axis, curve, snapshot.step)
            visible = value is not None and value >= ACTIVITY_YMIN
            if visible:
                axis.plot(
                    snapshot.step,
                    value,
                    marker="o",
                    ms=2.65,
                    mfc="white",
                    mec=color,
                    mew=0.65,
                    ls="none",
                    zorder=5,
                    gid=f"{key}-snapshot-{number}",
                )
            markers.append(
                {
                    "quantity": key,
                    "snapshot": number,
                    "t": snapshot.step,
                    "raw": float(values[snapshot.step]),
                    "display": value,
                    "visible": visible,
                    "method": method,
                }
            )
    _snapshot_guides(axis, [snap.step for snap in case.snapshots])
    if not top:
        handles = [plt.Line2D([], [], color=color, lw=0.8, label=f"${key}$") for key, color in RATE_COLORS.items()]
        axis.legend(
            handles=handles,
            loc="lower left",
            ncol=2,
            frameon=False,
            fontsize=6.1,
            handlelength=1.0,
            columnspacing=0.8,
            handletextpad=0.3,
            borderpad=0.1,
        )
    return {
        "panel": panel,
        "markers": markers,
        "quantities": summaries,
        "blocked_attempts": activity.blocked_attempts,
        "checked_graph_steps": activity.checked_graph_steps,
    }


def _indices(axis, case, panel, *, top):
    for key, color in INDEX_COLORS.items():
        axis.plot(case.steps / case.active_step, getattr(case, key), color=color, lw=0.8, label=f"${key}$")
    for snapshot in case.snapshots:
        step = snapshot.step / case.active_step
        for key, color in INDEX_COLORS.items():
            axis.plot(
                step,
                getattr(snapshot, key),
                marker=INDEX_MARKERS[key],
                ms=2.6,
                mfc="white",
                mec=color,
                mew=0.6,
                ls="none",
                zorder=4,
            )
    _snapshot_guides(axis, [snap.step / case.active_step for snap in case.snapshots])
    axis.set(xlim=(-0.015, 1.6), ylim=(-0.035, 1.045))
    axis.set_xticks([0, 0.5, 1, 1.5])
    axis.set_yticks([0, 0.5, 1])
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.16, lw=0.4)
    axis.tick_params(pad=1.3)
    axis.text(-0.15, 1.04, f"({panel})", transform=axis.transAxes, fontsize=8, va="bottom")
    if top:
        axis.tick_params(axis="x", bottom=False, labelbottom=False)
    else:
        axis.set_xlabel("$t_n$", labelpad=1.0)
        axis.legend(
            loc="lower right",
            ncol=3,
            frameon=False,
            fontsize=6.1,
            handlelength=0.9,
            handletextpad=0.25,
            columnspacing=0.6,
            borderpad=0.03,
        )


def _phase(axis, cases):
    offsets = {
        "a1": (-2, -10),
        "a2": (-21, -6),
        "a3": (-25, -12),
        "a4": (-25, -5),
        "b1": (4, -2),
        "b2": (4, -6),
        "b3": (-15, 9),
        "b4": (-4, 6),
    }
    for case, prefix, label, color in zip(cases, ("a", "b"), ("PbS", "SbP"), PATH_COLORS):
        axis.plot(case.I_p, case.I_h, color=color, lw=0.9, label=label)
        axis.plot([case.I_p[-1], 1], [case.I_h[-1], case.I_h[-1]], color=color, lw=0.7, ls=":")
        index = min(max(1, len(case.steps) // 3), len(case.steps) - 2)
        axis.annotate(
            "",
            xy=(case.I_p[index + 1], case.I_h[index + 1]),
            xytext=(case.I_p[index], case.I_h[index]),
            arrowprops={"arrowstyle": "->", "color": color, "lw": 0.8, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6},
        )
        for number, snapshot in enumerate(case.snapshots, 1):
            tag = f"{prefix}{number}"
            axis.plot(
                snapshot.I_p,
                snapshot.I_h,
                marker="o" if prefix == "a" else "D",
                ms=2.8,
                mfc="white",
                mec=color,
                mew=0.7,
                ls="none",
                zorder=4,
                gid=tag,
            )
            axis.annotate(
                tag,
                (snapshot.I_p, snapshot.I_h),
                xytext=offsets[tag],
                textcoords="offset points",
                fontsize=6.3,
                color=color,
                va="center",
                ha="right" if tag == "b4" else "left",
                annotation_clip=False,
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.35, "alpha": 0.75, "shrinkA": 1, "shrinkB": 2},
            )
    axis.set(xlim=(-0.04, 1.07), ylim=(-0.035, 1.07), xlabel="$I_p$", ylabel="$I_h$")
    axis.set_xticks([0, 0.5, 1])
    axis.set_yticks([0, 0.5, 1])
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(pad=1.0)
    axis.xaxis.labelpad = axis.yaxis.labelpad = 1
    axis.grid(alpha=0.15, lw=0.4)
    axis.text(-0.20, 1.02, "(g)", transform=axis.transAxes, fontsize=8, va="bottom")
    axis.legend(loc="lower right", frameon=False, fontsize=6.2, handlelength=1.0, borderpad=0.05, labelspacing=0.2)


def render_with_protocol(
    cases: tuple[CaseData, CaseData], activities: tuple[ActivityData, ActivityData]
) -> tuple[Figure, dict]:
    """Render the single formal design and return its measured display protocol."""
    if len(cases) != 2 or len(activities) != 2 or any(len(case.snapshots) != 4 for case in cases):
        raise ValueError("Figure 1 requires two complete four-snapshot cases and two activities")
    for case, activity in zip(cases, activities):
        if len(activity.R) != case.terminal_step:
            raise ValueError("activity duration differs from the saved case")
    with figure_style():
        figure = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
        networks = _network_rows(figure, cases)
        records, activity_top, index_top = [], None, None
        for case, activity, panel, bottom, top in zip(cases, activities, ("c", "d"), (TOP, BOTTOM), (True, False)):
            axis = figure.add_axes(
                [2.54 / FIGURE_WIDTH, bottom, 1.05 / FIGURE_WIDTH, ROW_HEIGHT], label=panel, sharex=activity_top
            )
            if top:
                activity_top = axis
            records.append(_activity(axis, case, activity, panel, top=top))
        for case, panel, bottom, top in zip(cases, ("e", "f"), (TOP, BOTTOM), (True, False)):
            axis = figure.add_axes(
                [3.78 / FIGURE_WIDTH, bottom, 1.15 / FIGURE_WIDTH, ROW_HEIGHT], label=panel, sharex=index_top
            )
            if top:
                index_top = axis
            _indices(axis, case, panel, top=top)
        _phase(
            figure.add_axes([5.35 / FIGURE_WIDTH, BOTTOM, 1.15 / FIGURE_WIDTH, TOP + ROW_HEIGHT - BOTTOM], label="g"),
            cases,
        )
        return figure, {
            "networks": networks,
            "activities": records,
            "activity_scale": {
                "x": "symlog",
                "base": 10,
                "linthresh": 1,
                "linscale": ACTIVITY_LINSCALE,
                "y": "log",
                "ymin": ACTIVITY_YMIN,
            },
            "positive_smoothing": {
                "half_window_steps": SMOOTH_HALF_WINDOW,
                "tail_style": "pale solid",
                "white_fraction": 0.45,
            },
            "axes_inches": {
                axis.get_label(): [
                    float(v)
                    for v in np.array(axis.get_position().bounds)
                    * [FIGURE_WIDTH, FIGURE_HEIGHT, FIGURE_WIDTH, FIGURE_HEIGHT]
                ]
                for axis in figure.axes
            },
        }


def figure_caption(cases: tuple[CaseData, CaseData]) -> str:
    """Caption exported with the figure so panel mapping stays with its producer."""
    pbs, sbp = cases
    return (
        r"Two pathways under random recommendation with $n=500$, expected out-degree $15$, "
        r"$\epsilon=.45$, $q=.025$, $p=.1$, $k_h=3$ and $k_r=10$."
        "\n"
        r"(a,b) Network snapshots for PbS ($\alpha=.05$) and SbP ($\alpha=.005$) "
        r"at $t_n=t/t_a=.1,.25,.5,1$; color gives opinion."
        "\n"
        r"(c,d) Per-agent rewiring rate $R$ and mean absolute opinion change $V$ on raw time. "
        r"Pale lines average positive observations in $[t-15,t+15]$ after each series' first zero; zeros are omitted."
        "\n"
        r"(e,f) State indices on normalized time. Guides and hollow markers in (c--f) locate snapshots."
        "\n"
        r"(g) $I_p$--$I_h$ paths with "
        rf"$I_w={pbs.pathway_index:.3f}$ and ${sbp.pathway_index:.3f}$, respectively; "
        r"dotted segments show endpoint completion."
        "\n"
        rf"The runs have $(t_a,T)=({pbs.active_step},{pbs.terminal_step})$ "
        rf"and $({sbp.active_step},{sbp.terminal_step})$."
        "\n"
    )
