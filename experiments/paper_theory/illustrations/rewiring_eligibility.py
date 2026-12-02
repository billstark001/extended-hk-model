"""Plot exact eligibility and removal coefficients for a fixed source row."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from common.plotting.figures import save
from theory.exposure import at_least_one

STYLE = Path(__file__).with_name("theory_paper.mplstyle")

LISTS = ((6, 4), (15, 10), (30, 20), (60, 40))
STYLES = (("#d55e00", "--"), ("#0072b2", "-"), ("#009e73", "-."), ("#555555", ":"))
P_REC = 0.3
D_REF = 0.4


def plot_eligibility(pairs, output, stem):
    grid = np.geomspace(1e-3, 1, 601)
    fig, (ax_a, ax_h, ax_avg, ax_cond) = plt.subplots(1, 4, layout="constrained")

    panels = (
        (ax_a, "(a) Recommendation", r"$A_a$", P_REC),
        (ax_h, "(b) Rewiring", r"$h_a$", D_REF),
        (ax_avg, "(c) All out-edges", r"$h_a/k_{\rm N}$", D_REF),
        (ax_cond, "(d) Discordant edges", r"$h_a/(k_{\rm N}d)$", D_REF),
    )
    for ax, title, ylabel, reference in panels:
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 1.045)
        ax.set_xticks([0.001, 0.01, 0.1, 1])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set(title=title, ylabel=ylabel)
        ax.axvline(reference, color="0.65", linewidth=0.55, linestyle="--")
    ax_a.set_xlabel(r"Concordance $p_{{\rm R},a}$")
    for ax in (ax_h, ax_avg, ax_cond):
        ax.set_xlabel(r"Discordance $d$")
    for ax in (ax_a, ax_h, ax_cond):
        ax.set_ylim(0, 1.055)
        ax.set_yticks(np.linspace(0, 1, 6))
    ax_avg.set_yscale("log")
    ax_avg.set_ylim(5e-4, 2.5e-1)

    handles = []
    for (k, k_r), (color, style) in zip(pairs, STYLES, strict=True):
        eligible_rec = at_least_one(P_REC, k_r)
        h = eligible_rec * at_least_one(grid, k)
        h_ref = eligible_rec * at_least_one(D_REF, k)
        for (ax, _, _, reference), curve, value in zip(
            panels,
            (at_least_one(grid, k_r), h, h / k, h / (k * grid)),
            (eligible_rec, h_ref, h_ref / k, h_ref / (k * D_REF)),
            strict=True,
        ):
            (line,) = ax.plot(grid, curve, color=color, linestyle=style)
            ax.plot(
                reference,
                value,
                "o",
                color=color,
                markersize=2.7,
                markeredgecolor="white",
                markeredgewidth=0.35,
                zorder=4,
            )
            if ax is ax_a:
                line.set_label(rf"$({k},\,{k_r})$")
                handles.append(line)

    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=len(pairs),
        title=r"List lengths $(k_{\rm N},k_{\rm R})$",
        title_fontsize=7,
    )

    save(fig, Path(output) / stem)


def render(output):
    """Draw both finite-list allocations using the canonical exposure probability."""
    swapped = tuple((k_r, k) for k, k_r in LISTS)
    with plt.style.context(STYLE):
        plot_eligibility(LISTS, output, "rewiring_eligibility")
        plot_eligibility(swapped, output, "rewiring_eligibility_2to3")
