"""Two-row microscopic relaxation decomposition conditional on four initial states."""

from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .figure_style import COLORS, RULES, list_figure_style, save_list_figure
from .relaxation_figures import BLUE, GRAY, INK, POLICIES, _style, _unique

STATES = range(4)
GREEN, PURPLE = "#009472", "#985984"
TIMING = ("share", "timing_R", "timing_M")
STEPS = ("log_replacement", "log_post", "log_node")


def _inputs(data, selected):
    def index(table, *keys):
        rows = [
            row
            for row in data.rows("relaxation_full_" + table, None)
            if row["model"] == "micro" and all(row.get(k) == v for k, v in selected.items())
        ]
        return _unique(rows, ("dynamics", *keys))

    clocks = index("clocks", "initial", "rec")
    changes = index("contrasts", "initial")
    means = index("means")
    if (
        set(clocks) != set(product(RULES, STATES, POLICIES))
        or set(changes) != set(product(RULES, STATES))
        or set(means) != set(product(RULES))
        or any(row["initials"] != len(STATES) for row in means.values())
    ):
        raise ValueError("microscopic_relaxation requires HK and Deffuant with both policies on states 0 through 3")
    conditions = {(r["population"], r["epsilon"], r["ratio"], r["processes"]) for r in clocks.values()}
    if len(conditions) != 1:
        raise ValueError("expected one matched microscopic cohort with equal process counts")
    samples = data.plan["analysis_protocol"]["bootstrap_samples"]
    for row in clocks.values():
        _validate(row, ("w", "gap"), samples)
    for (rule,), mean in means.items():
        _validate(
            mean, (*STEPS, *TIMING, "drop", "d_edge", "w_random", "w_opinion", "gap_random", "gap_opinion"), samples
        )
        points = [changes[rule, i] for i in STATES]
        if any(
            not np.isclose(mean[k], np.mean([r[k] for r in points]), rtol=0, atol=1e-9)
            for k in (*STEPS, *TIMING, "ref", "drop", "d_edge")
        ):
            raise ValueError("expected equal initial-state weights in the microscopic contrasts")
        if mean["remainder"] != 0 or not np.isclose(
            sum(mean[k] for k in TIMING) + mean["ref"], mean["d_edge"], rtol=0, atol=1e-9
        ):
            raise ValueError("expected a full-window edge decomposition with no tail")
        if not np.isclose(
            mean["log_replacement"] + mean["log_post"] - mean["log_node"], -mean["drop"], rtol=0, atol=1e-9
        ):
            raise ValueError("log steps do not sum to the Opinion4 minus Random contrast")
    return clocks, changes, means, conditions.pop()


def _validate(row, keys, samples):
    for key in keys:
        values = [row.get(key + suffix) for suffix in ("", "_lo", "_hi")]
        if row.get(key + "_valid") != samples or None in values or not np.isfinite(values).all():
            raise ValueError(f"expected complete paired bootstrap estimates for {key}")


def _signed(value, digits=2):
    return f"{value:+.{digits}f}".replace("-", "−")


def _interval(ax, x, row, key, marker=None, color=INK, size=3.25, sign=1):
    y = sign * row[key]
    lo, hi = sorted(sign * row[key + suffix] for suffix in ("_lo", "_hi"))
    ax.plot([x, x], [lo, hi], lw=0.72, color=color, marker="_", ms=3, mew=0.65, zorder=4)
    if marker:
        ax.plot(x, y, marker, ms=size, mew=0.58, color=color, zorder=5)
    return lo, hi


def _waterfall(ax, mean, points):
    ax.set_ylabel(r"$\Delta_{\mathrm{O4}}-\Delta_{\mathrm{Rnd}}$")
    ax.set_xlim(-0.61, 3.71)
    ax.set_xticks(range(4), [r"$R$", r"$M^{*}$", r"$-\rho$", "Net"])
    level = 0.0
    for i, (key, color) in enumerate(zip(STEPS, (BLUE, GREEN, COLORS[4]))):
        step = -mean[key] if i == 2 else mean[key]
        ax.bar(i, step, bottom=level, width=0.78, color=color, zorder=3)
        level += step
        ax.plot([i + 0.39, i + (0.61 if i < 2 else 0.89)], [level] * 2, color=INK, lw=0.59)
        if i < 2:
            ax.annotate(
                _signed(step, 3),
                (i, level),
                xytext=(0, 2.7),
                textcoords="offset points",
                fontsize=6.7,
                ha="center",
                va="bottom",
            )
        else:
            ax.text(
                i,
                level - step / 2,
                _signed(step, 3),
                ha="center",
                va="center",
                rotation=90,
                color="white",
                fontsize=7,
                zorder=4,
            )
    low, _ = _interval(ax, 2.95, mean, "drop", "D", sign=-1)
    ax.plot([3.39] * len(points), points, "o", mec=GRAY, mfc="white", ms=3, mew=0.56, zorder=4)
    ax.annotate(
        _signed(-mean["drop"], 3),
        (2.95, low),
        xytext=(-3, -3.8),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=6.9,
    )


def _paired(ax, key, rule, clocks, mean):
    ax.set_xlim(-0.55, 4.67)
    ax.set_xticks([*STATES, 4.05], [*map(str, STATES), "Mean"])
    ax.set_ylabel(r"Loss share $\lambda_{\mathrm{rw}}$" if key == "w" else r"$\hat{\mu}_M-\hat{\mu}_R$")
    ax.axvline(3.53, color=".65", ls=":", lw=0.62)
    for i in (*STATES, None):
        pooled = i is None
        x = 4.05 if pooled else i
        pair = (
            [(mean, key + "_random"), (mean, key + "_opinion")]
            if pooled
            else [(clocks[rule, i, policy], key) for policy in POLICIES]
        )
        positions = [x - 0.113, x + 0.113]
        ax.plot(positions, [r[k] for r, k in pair], color=".2" if pooled else ".63", lw=1.15 if pooled else 0.78)
        for pos, color, (row, metric) in zip(positions, POLICIES.values(), pair):
            _interval(ax, pos, row, metric, "s" if pooled else "o", color, 3.65 if pooled else 3.05)


def _edge(ax, mean):
    ax.set_xlim(-0.61, 3.63)
    ax.set_ylabel(r"Contribution to $\delta_{\rm rec}\hat\Theta_E$")
    ax.set_xticks(range(4), [r"$C_\lambda$", r"$C_R$", r"$C_M$", "Net"])
    for i, (key, color) in enumerate(zip((*TIMING, "d_edge"), (PURPLE, BLUE, GREEN, INK))):
        value = mean[key]
        if key != "d_edge":
            ax.bar(i, value, color=color, width=0.64, zorder=2)
        lo, hi = _interval(ax, i, mean, key, "D" if key == "d_edge" else None)
        up = value > 0
        ax.annotate(
            _signed(value),
            (i, hi if up else lo),
            xytext=(0, 2.6 if up else -2.3),
            textcoords="offset points",
            ha="center",
            va="bottom" if up else "top",
            fontsize=6.5,
        )


def _draw(clocks, changes, means):
    fig = plt.figure(figsize=(7.1, 3.66))
    columns = ((0.063, 0.194), (0.314, 0.181), (0.545, 0.18), (0.795, 0.194))
    for i, rule in enumerate(RULES):
        name = ("HK", "Deffuant")[i]
        titles = (name + r" / Change in $\Delta$", "Replacement share", "Centroid gap", "Edge-time change")
        axes = [fig.add_axes((x, (0.58, 0.161)[i], w, 0.354)) for x, w in columns]
        for j, (ax, title) in enumerate(zip(axes, titles)):
            _style(ax, f"({'abcdefgh'[4 * i + j]}) {title}", zero=j != 1)
            if not i:
                ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
            elif j in (1, 2):
                ax.set_xlabel("Initial state")
        mean = means[rule,]
        _waterfall(axes[0], mean, [-changes[rule, state]["drop"] for state in STATES])
        _paired(axes[1], "w", rule, clocks, mean)
        _paired(axes[2], "gap", rule, clocks, mean)
        _edge(axes[3], mean)
    for j, (low, high, ticks) in enumerate(((-2.03, 0.75, 6), (0.557, 0.919, 4), (-1.25, 4.76, 7), (-0.46, 1.2, 9))):
        pair = fig.axes[j::4]
        ymin = min(ax.dataLim.ymin for ax in pair)
        ymax = max(ax.dataLim.ymax for ax in pair)
        margin = (ymax - ymin) * (0.13 if j in (0, 3) else 0.06)
        for ax in pair:
            ax.set_ylim(min(low, ymin - margin), max(high, ymax + margin))
            ax.yaxis.set_major_locator(MaxNLocator(ticks, steps=[1, 2, 5, 10], prune="both"))
    handles = [Line2D([], [], color=color, marker="o", ls="", label=p) for p, color in POLICIES.items()]
    for marker, face, label in (
        ("s", INK, "Four-state mean"),
        ("o", "white", "State contrast"),
        ("D", INK, "Net change"),
    ):
        handles.append(Line2D([], [], marker=marker, ls="", mec=INK, mfc=face, label=label, color=INK, ms=3.3))
    fig.legend(
        handles=handles,
        ncol=5,
        loc="center",
        bbox_to_anchor=(0.5, 0.035),
        columnspacing=1.7,
        handlelength=1,
        handletextpad=0.46,
    )
    return fig


def render(data, output, selected):
    clocks, changes, means, (population, epsilon, ratio, count) = _inputs(data, selected)
    protocol = data.plan["analysis_protocol"]
    horizon = protocol["relaxation"]["horizon"]
    caption = (
        f"Microscopic relaxation under Random and Opinion4. Rows show HK and Deffuant at N = {population:g}, "
        f"epsilon = {epsilon:g} and r = {ratio:g}. Each estimate uses the conditional mean of {count} processes "
        "per policy and initial state. The four initial states have equal weight. "
        f"All signed loss moments use the full window through tau = {horizon:g}. Confirmed early stops are held "
        "at their final values. (a,e) Opinion4 minus Random change in Delta = log(edge time / node time). "
        "The replacement (R) and post-replacement (M*) steps add to the log edge-time factor. Each divides "
        "the change in its amplitude-normalized first moment by the logarithmic mean of the two edge times. "
        "M* includes the terminal-reference correction. The third step subtracts the log node-time factor. "
        "Open circles show individual state contrasts. (b,f) Replacement share of signed edge loss. "
        "(c,g) Post-replacement minus replacement loss centroid. Positive values place replacement earlier. "
        "Lines connect the policies within each state or between the two policy means. "
        "(d,h) Symmetric decomposition of the edge-time change into the share and two timing contributions, "
        "in scaled time units. Diamonds show net changes, including the terminal-reference correction. "
        f"Whiskers give conditional {protocol['confidence_level']:.0%} intervals from "
        f"{protocol['bootstrap_samples']:,} paired whole-process bootstrap samples."
    )
    if protocol["relaxation"]["smoke"]:
        caption = "Software smoke test only. " + caption
    stem = Path(output) / "microscopic_relaxation"
    with plt.rc_context(list_figure_style()):
        save_list_figure(_draw(clocks, changes, means), stem)
    stem.with_suffix(".txt").write_text(caption + "\n", encoding="utf-8")
    return {
        "files": [stem.name + ext for ext in (".pdf", ".png", ".txt")],
        "parameters": selected,
        "caption": caption,
        "decomposition_cutoff_tau": horizon,
        "maximum_absolute_mean_reference": max(abs(r["ref"]) for r in means.values()),
    }
