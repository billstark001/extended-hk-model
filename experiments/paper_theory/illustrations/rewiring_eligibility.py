"""List lengths and removal rates at fixed per-item probabilities (Figure S2)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from theory.exposure import at_least_one

from ..evidence.figure_style import list_figure_style, save_list_figure

TOTALS = {10: "#c2530b", 25: "#126ea9", 50: "#008863", 100: "#59575d"}
ALLOCATIONS = {(3, 2): "-", (2, 3): (0, (3, 1.85))}
P_REC = 0.3


def coefficients(grid, k_n, k_r):
    """Sweep recommendation concordance in (a), then neighbor discordance in (b–d)."""
    h = at_least_one(grid, k_n) * at_least_one(P_REC, k_r)
    return at_least_one(grid, k_r), h, h / k_n, h / (k_n * grid)


def list_lengths():
    """Compare swapped allocations at the same total length on all four axes."""
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.8))
    fig.subplots_adjust(left=0.058, right=0.987, bottom=0.315, top=0.895, wspace=0.495)
    panels = (
        ("Recommendation", r"$A_{\mathrm{R},a}$"),
        ("Rewiring eligibility", r"$h_a$"),
        ("All outgoing ties", r"$h_a/k_{\mathrm{N}}$"),
        ("Discordant ties", r"$h_a/(k_{\mathrm{N}}d)$"),
    )
    for i, (ax, (title, ylabel)) in enumerate(zip(axes, panels, strict=True)):
        ax.set_title(f"({chr(97 + i)}) {title}", loc="left")
        ax.set(xscale="log", xlim=(0.001, 1.05), xticks=[0.001, 0.01, 0.1, 1])
        ax.set_xlabel(r"Concordance $p_{\mathrm{R},a}$" if i == 0 else r"Discordance $d$")
        ax.set_ylabel(ylabel, labelpad=1)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(True, lw=0.32, alpha=0.4, color="#bcbcbc")
        if i == 2:
            ax.set(yscale="log", ylim=(0.0006, 0.32))
            ax.yaxis.set_minor_locator(NullLocator())
        else:
            ax.set(ylim=(-0.035, 1.045), yticks=np.linspace(0, 1, 6))

    grid = np.geomspace(0.001, 1, 601)
    for total, color in TOTALS.items():
        for (a, b), style in ALLOCATIONS.items():
            unit = total // (a + b)
            for ax, curve in zip(axes, coefficients(grid, a * unit, b * unit), strict=True):
                ax.plot(grid, curve, color=color, ls=style, lw=0.84 if total == 25 else 0.72)

    totals = [Line2D([], [], color=c, lw=1.5, label=str(n)) for n, c in TOTALS.items()]
    ratios = [Line2D([], [], color="#222222", ls=s, lw=0.96, label=f"{a} : {b}") for (a, b), s in ALLOCATIONS.items()]
    for x, label, center, handles in (
        (0.037, r"Total length $k_{\mathrm{N}}+k_{\mathrm{R}}$", 0.376, totals),
        (0.586, r"Allocation $k_{\mathrm{N}}:k_{\mathrm{R}}$", 0.858, ratios),
    ):
        fig.text(x, 0.057, label, va="center", fontsize=7.2)
        fig.legend(
            handles=handles,
            ncol=len(handles),
            loc="center",
            bbox_to_anchor=(center, 0.057),
            handletextpad=0.5,
            columnspacing=1.4,
        )
    return fig


def render(output):
    with plt.rc_context(list_figure_style()):
        save_list_figure(list_lengths(), Path(output) / "list_lengths")
