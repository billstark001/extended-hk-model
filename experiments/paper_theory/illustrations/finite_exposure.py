"""Reproduce the finite exposure example from the old-state list distribution."""

from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import lcm, prod
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle

from common.plotting.figures import save

STYLE = Path(__file__).with_name("theory_paper.mplstyle")
RECEIVER = Fraction(0)
EPSILON = Fraction(2, 5)
ALPHA_STEP = Fraction(1, 2)
K_N = K_R = 2
FOLLOWEE = {Fraction(-3, 10): Fraction(1, 2), Fraction(4, 5): Fraction(1, 2)}
RECOMMENDATION = {
    Fraction(-3, 10): Fraction(1, 8),
    Fraction(0): Fraction(1, 8),
    Fraction(3, 10): Fraction(1, 4),
    Fraction(4, 5): Fraction(1, 2),
}
BLUE = "#0072b2"
ORANGE = "#d55e00"
GREEN = "#136f55"
RED = "#b44a56"
PURPLE = "#7b61a8"
GRAY = "#6b7280"


def exposure_lists(law, length):
    for entries in product(law.items(), repeat=length):
        opinions, probabilities = zip(*entries)
        yield opinions, prod(probabilities)


def concordant(y):
    return abs(y - RECEIVER) <= EPSILON


def destination(y):
    return RECEIVER + ALPHA_STEP * (y - RECEIVER)


def enumerate_step():
    counts, hk, deffuant, rewiring = (defaultdict(Fraction) for _ in range(4))
    for (neighbors, neighbor_mass), (recommendations, rec_mass) in product(
        exposure_lists(FOLLOWEE, K_N), exposure_lists(RECOMMENDATION, K_R)
    ):
        mass = neighbor_mass * rec_mass
        concordant_rec = [y for y in recommendations if concordant(y)]
        concordant_nbr = [y for y in neighbors if concordant(y)]
        discordant_nbr = [y for y in neighbors if not concordant(y)]
        counts[len(concordant_nbr), len(concordant_rec)] += mass

        accepted = concordant_nbr + concordant_rec
        if accepted:
            hk[destination(sum(accepted) / len(accepted))] += mass
            for y in accepted:
                deffuant[destination(y)] += mass / len(accepted)
        else:
            hk[RECEIVER] += mass
            deffuant[RECEIVER] += mass

        if discordant_nbr and concordant_rec:
            for y in discordant_nbr:
                rewiring[y] -= mass / len(discordant_nbr)
            for y in concordant_rec:
                rewiring[y] += mass / len(concordant_rec)
    return counts, hk, deffuant, rewiring


def plot_exposures(ax):
    positions = [float(y) for y in sorted(FOLLOWEE.keys() | RECOMMENDATION.keys())]
    ax.axvspan(float(RECEIVER - EPSILON), float(RECEIVER + EPSILON), color=BLUE, alpha=0.10, lw=0)
    ax.axvline(float(RECEIVER), color="0.5", linestyle=":", linewidth=0.55)
    handles = []
    for law, shift, color, label in (
        (FOLLOWEE, -0.028, BLUE, r"Followee $n$"),
        (RECOMMENDATION, 0.028, ORANGE, r"Recommendation $r_a$"),
    ):
        bars = ax.bar(
            [float(y) + shift for y in law], [float(p) for p in law.values()], width=0.048, color=color, label=label
        )
        handles.append(bars)
    ax.set(
        title="(a) Single exposures",
        xlabel=r"Exposure opinion $y$",
        ylabel="Probability mass",
        xlim=(-0.49, 0.95),
        ylim=(0, 0.61),
        xticks=positions,
        yticks=(0, 0.25, 0.5),
    )
    return handles


def plot_counts(ax, counts):
    ax.grid(False)
    ax.tick_params(length=0)
    # The lower-right block has a discordant followee and a concordant recommendation.
    for xy, width, height, color in (((0.5, -0.5), K_R, K_N, PURPLE), ((-0.5, -0.5), 1, 1, GRAY)):
        ax.add_patch(
            Rectangle(xy, width, height, facecolor=to_rgba(color, 0.12), edgecolor=color, linewidth=0.75, zorder=2)
        )
    ax.vlines([j - 0.5 for j in range(K_R + 2)], -0.5, K_N + 0.5, color="0.86", lw=0.45)
    ax.hlines([j - 0.5 for j in range(K_N + 2)], -0.5, K_R + 0.5, color="0.86", lw=0.45)
    denominator = lcm(*(probability.denominator for probability in counts.values()))
    for (u, v), probability in counts.items():
        ax.text(v, u, f"${int(probability * denominator)}/{denominator}$", ha="center", va="center")
    ax.set(
        title="(b) Concordant counts",
        xlabel=r"Recommendations $v$",
        ylabel=r"Followees $u$",
        xlim=(-0.5, K_R + 0.5),
        ylim=(-0.5, K_N + 0.5),
        xticks=range(K_R + 1),
        yticks=range(K_N + 1),
    )


def plot_destinations(ax, hk, deffuant):
    mean = sum(z * p for z, p in hk.items())
    ax.axvline(float(mean), color="0.5", linestyle="--", linewidth=0.55)
    handles = []
    for law, color, line_style, marker, label in (
        (deffuant, ORANGE, "-", "D", "Deffuant"),
        (hk, BLUE, "--", "o", "HK"),
    ):
        locations = [float(z) for z in law]
        masses = [float(p) for p in law.values()]
        ax.vlines(locations, 0, masses, color=color, linestyle=line_style, linewidth=0.8)
        (markers,) = ax.plot(
            locations,
            masses,
            linestyle="none",
            marker=marker,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.35,
            markersize=3.5,
            label=label,
        )
        handles.append(markers)
    ax.set(
        title="(c) Opinion destinations",
        xlabel=r"Destination opinion $z$",
        ylabel="Probability mass",
        xlim=(-0.178, 0.178),
        ylim=(0, 0.64),
        xticks=(-0.15, 0, 0.15),
        yticks=(0, 0.2, 0.4, 0.6),
    )
    return handles[::-1]


def plot_rewiring(ax, rewiring):
    ax.axhline(0, color="0.4", linewidth=0.45)
    for y, mass in sorted(rewiring.items()):
        color = GREEN if mass > 0 else RED
        ax.bar(float(y), float(mass), width=0.085, color=color)
        ax.annotate(
            f"${mass}$",
            (float(y), float(mass)),
            xytext=(0, 3 if mass > 0 else -3),
            textcoords="offset points",
            ha="center",
            va="bottom" if mass > 0 else "top",
            fontsize=7,
            color=color,
        )
    ax.set(
        title="(d) Gain and loss",
        xlabel=r"Target opinion $y$",
        ylabel="Signed mass",
        xlim=(-0.49, 0.95),
        ylim=(-0.73, 0.53),
        xticks=(-0.3, 0, 0.3, 0.8),
        yticks=(-0.5, -0.25, 0, 0.25, 0.5),
    )


def render(output):
    """Draw the exact finite-exposure example into an explicit directory."""
    output = Path(output)
    counts, hk, deffuant, rewiring = enumerate_step()
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, 4, layout="constrained")
        exposure_handles = plot_exposures(axes[0])
        plot_counts(axes[1], counts)
        update_handles = plot_destinations(axes[2], hk, deffuant)
        plot_rewiring(axes[3], rewiring)
        fig.legend(handles=exposure_handles + update_handles, loc="outside lower center", ncols=4)
        save(fig, output / "finite_exposure")
    return {"counts": counts, "hk": hk, "deffuant": deffuant, "rewiring": rewiring}
