"""Publication panels and embeddable tables from conditional grid-audit statistics."""

from __future__ import annotations

import math
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullFormatter

from common.io.atomic import atomic_path
from common.io.json import sha
from common.plotting.figures import save

from .figure_style import publication_style

METRICS = (("w1", 1, r"Terminal $W_1$"), ("d_node", 100, r"Node $100D_\rho$"), ("d_edge", 100, r"Edge $100D_E$"))
STYLES = (("#166da8", "o"), ("#bd4e19", "s"), ("#007c65", "^"), ("#805398", "D"))
BAND = "#e8e8e8"


def _index(rows):
    if not rows:
        raise ValueError("no grid audit rows")
    axes = [sorted({row[key] for row in rows}) for key in ("epsilon", "initial", "bins")]
    cells = {(r["epsilon"], r["initial"], r["bins"]): r for r in rows}
    if len(cells) != len(rows) or set(cells) != set(product(*axes)) or rows[0]["reference_bins"] not in axes[2]:
        raise ValueError("expected one row per grid audit cell including the reference")
    fixed = (
        "processes",
        "tau",
        "comparison_bins",
        "reference_bins",
        "population",
        "ratio",
        "alpha",
        "quadrature",
        "opinion_method",
        "dynamics",
        "recommender",
        "bootstrap_samples",
        "confidence_level",
        "bootstrap_seed",
    )
    if any(r[k] != rows[0][k] for k in fixed for r in rows):
        raise ValueError("mixed grid audit designs")
    if (rows[0]["dynamics"], rows[0]["recommender"], rows[0]["opinion_method"]) != ("hk", "random", "measure_moving"):
        raise ValueError("expected the HK Random moving-support design")
    for (eps, initial, _), row in cells.items():
        base = cells[eps, initial, axes[2][0]]
        start = cells[axes[0][0], initial, axes[2][0]]
        if any(row[k] != start[k] for k in ("initial_hash", "process_seeds")) or any(
            row[k] != base[k] for k in ("micro_relaxation_node", "micro_relaxation_edge")
        ):
            raise ValueError("microscopic reference changes across prediction grids")
        for key, _, _ in METRICS:
            point, lo, hi = (row[key + suffix] for suffix in ("", "_lower", "_upper"))
            if (
                (point is None and (key == "w1" or lo is not None))
                or ((lo is None) != (hi is None))
                or (row["processes"] == 1 and lo is not None)
                or (row["processes"] > 1 and key == "w1" and lo is None)
                or (lo is not None and lo > hi)
                or any(v is not None and (not math.isfinite(v) or v < 0) for v in (point, lo, hi))
            ):
                raise ValueError(f"invalid conditional estimate or interval for {key}")
    return cells, *axes


def _number(value, factor):
    if value is None:
        return "--"
    if not math.isfinite(value):
        raise ValueError("nonfinite grid audit statistic")
    mantissa, _, exponent = f"{factor * value:.4g}".partition("e")
    if exponent:
        mantissa += rf"\times10^{{{int(exponent)}}}"
    return "$" + mantissa + "$"


def _table(cells, epsilons, initials, bins, kind):
    energy = kind == "energy"
    clock = kind == "relaxation"
    headers = [r"$\epsilon$", "Initial"]
    if energy or clock:
        headers.append("$X$")
    if clock:
        headers.append("Micro")
    headers.extend(f"$B={b}$" for b in bins)
    alignment = "c" * (2 + int(energy or clock)) + "r" * (len(bins) + int(clock))
    lines = [r"\begin{tabular}{@{}" + alignment + "@{}}", r"\toprule", " & ".join(headers) + r" \\", r"\midrule"]
    for eps in epsilons:
        if eps != epsilons[0]:
            lines.append(r"\addlinespace")
        for initial in initials:
            group = [cells[eps, initial, b] for b in bins]
            for channel in ("node", "edge") if energy or clock else ("w1",):
                fields = [f"{eps:g}", str(initial)]
                if energy or clock:
                    fields.append(r"$\rho$" if channel == "node" else "$E$")
                key = ("d_" if energy else "relaxation_" if clock else "") + channel
                if clock:
                    fields.append(_number(group[0]["micro_" + key], 1))
                fields.extend(_number(r[key], 100 if energy else 1) for r in group)
                lines.append(" & ".join(fields) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def _scale(axis, rows, key, factor):
    rows = list(rows)
    values = [v * factor for r in rows for suffix in ("", "_lower", "_upper") if (v := r[key + suffix]) is not None]
    positive = [v for v in values if v > 0]
    if positive and max(positive) / min(positive) > 25:
        # A bootstrap endpoint can be zero to rounding error. Anchor the
        # linear region to point estimates so those endpoints stay visible.
        points = [r[key] * factor for r in rows if r[key] is not None and r[key] > 0]
        smallest = min(points, default=max(positive))
        if min(values) < smallest * 1e-4:
            threshold = 10.0 ** math.ceil(math.log10(smallest))
            axis.set_yscale("symlog", linthresh=threshold)
            axis.set_ylim(-0.08 * threshold, 1.6 * max(positive))
        else:
            axis.set_yscale("log")
        axis.yaxis.set_minor_formatter(NullFormatter())
    else:
        axis.set_ylim(0, 1.12 * max(positive) if positive else 1)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    return axis.get_yscale()


def _plot(cells, epsilons, initials, bins, output):
    reference = next(iter(cells.values()))["reference_bins"]
    x = np.arange(len(bins))
    offsets = np.linspace(-0.15, 0.15, len(initials)) if len(initials) > 1 else [0]
    fig, axes = plt.subplots(
        len(METRICS),
        len(epsilons),
        squeeze=False,
        sharex=True,
        sharey="row",
        figsize=(max(3.6, 0.6 + 2.1 * len(epsilons)), 5.5),
    )
    styles = [STYLES[i % len(STYLES)] for i in range(len(initials))]
    scales = {}
    for i, (key, factor, label) in enumerate(METRICS):
        axes[i, 0].set_ylabel(label)
        for j, eps in enumerate(epsilons):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(rf"$\epsilon={eps:g}$")
            ax.set_title(f"({chr(97 + i * len(epsilons) + j)})", loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xticks(x, bins)
            ax.set_xlim(-0.45, len(bins) - 0.55)
            ax.grid(axis="y", linewidth=0.4, alpha=0.35)
            center = bins.index(reference)
            ax.axvspan(center - 0.28, center + 0.28, color=BAND, lw=0, zorder=0)
            for initial, (color, marker), shift in zip(initials, styles, offsets):
                group = [cells[eps, initial, b] for b in bins]
                y = [np.nan if r[key] is None else factor * r[key] for r in group]
                # A percentile interval can exclude the point. Draw its actual endpoints.
                for pos, row in zip(x + shift, group):
                    if row[key + "_lower"] is not None:
                        ends = [factor * row[key + suffix] for suffix in ("_lower", "_upper")]
                        ax.plot([pos, pos], ends, color=color, marker="_", ms=3, lw=0.7, zorder=2)
                ax.plot(x + shift, y, color=color, marker=marker, markerfacecolor="white", zorder=3, clip_on=False)
            if not any(cells[eps, initial, b][key] is not None for initial, b in product(initials, bins)):
                ax.text(0.5, 0.5, "Undefined", transform=ax.transAxes, ha="center")
        scales[key] = _scale(axes[i, 0], cells.values(), key, factor)
    handles: list[Line2D | Patch] = [
        Line2D([], [], color=c, marker=m, markerfacecolor="white", label=f"Initial {s}")
        for s, (c, m) in zip(initials, styles)
    ]
    handles.append(Patch(facecolor=BAND, label=rf"Reference $B={reference}$"))
    ncols = min(len(handles), 5 if len(epsilons) > 1 else 3)
    fig.legend(handles=handles, loc="lower center", frameon=False, ncols=ncols, columnspacing=1.3, handlelength=1.6)
    bottom = 0.04 * math.ceil(len(handles) / ncols)
    fig.tight_layout(rect=(0, bottom + 0.026, 1, 1), h_pad=0.5, w_pad=0.7)
    fig.supxlabel(r"Prediction grid $B$", y=bottom + 0.007, fontsize=8)
    thresholds = {
        key: float(axes[i, 0].yaxis.get_transform().linthresh)
        for i, (key, _, _) in enumerate(METRICS)
        if scales[key] == "symlog"
    }
    save(fig, output / "grid_audit")
    return scales, thresholds


def _caption(row, initials):
    count = row["processes"]
    caption = (
        f"Prediction grid sensitivity for HK Random with N = {row['population']}, r = {row['ratio']:g}, "
        f"alpha = {row['alpha']:g} and {row['quadrature']}-point Gauss-Hermite quadrature. "
        "For each initial state and confidence radius, all moving-support predictions are compared with "
        f"the same {'microscopic process' if count == 1 else str(count) + ' microscopic processes'}. "
        "Terminal W1 compares the predicted and conditional mean microscopic opinion distributions "
        f"on a common {row['comparison_bins']}-bin grid at tau = {row['tau']:g}. "
        "Node and edge panels report 100 times the time-averaged absolute energy gap divided by the "
        "corresponding initial microscopic mean energy. The shaded band marks the reference prediction grid. "
    )
    if count > 1:
        caption += (
            f"Bars show {100 * row['confidence_level']:g}% percentile intervals from "
            f"{row['bootstrap_samples']} whole-process bootstrap resamples conditional on each initial state. "
        )
    if len(initials) > 1:
        caption += "Small horizontal offsets separate initial states."
    return caption.rstrip()


def render(rows, output: Path):
    """Export the observed prediction errors, conditional intervals and finite-window relaxation times."""
    rows = list(rows)
    cells, epsilons, initials, bins = _index(rows)
    caption = _caption(rows[0], initials)
    text = {}
    for kind in ("audit", "energy", "relaxation"):
        text[f"grid_{kind}.tex"] = _table(cells, epsilons, initials, bins, kind)
    with plt.rc_context(publication_style()):
        scales, thresholds = _plot(cells, epsilons, initials, bins, output)
    for key, threshold in thresholds.items():
        label = {"w1": "terminal W1", "d_node": "node", "d_edge": "edge"}[key]
        caption += f" The {label} axis is linear through {threshold:g} and logarithmic above it."
    text["grid_audit.txt"] = caption + "\n"
    for name, body in text.items():
        with atomic_path(output / name) as tmp:
            tmp.write_text(body, encoding="utf-8", newline="\n")
    return {
        "files": {name: sha(output / name) for name in (*text, "grid_audit.pdf", "grid_audit.png")},
        "renderer_sha256": sha(__file__),
        "layout": {
            "epsilons": epsilons,
            "initials": initials,
            "bins": bins,
            "reference_bins": rows[0]["reference_bins"],
            "scales": scales,
            "linear_thresholds": thresholds,
            "tables": {
                "grid_audit.tex": "Terminal W1 in opinion units",
                "grid_energy.tex": "100 D_X for node and edge energies",
                "grid_relaxation.tex": "Finite-window relaxation of the microscopic mean and predictions in tau units",
            },
        },
        "caption": caption,
    }
