"""Population structure and replication variance from microscopic paths only."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common.plotting.figures import save

from .figure_style import COLORS, LABELS, RULES
from .protocol import KERNELS

STRUCTURE = "micro_population_structure"
VARIATION = "micro_population_variation"


def render(tables, output, *, parameters=None):
    """Plot saved estimates; terminal states retain each path's stopping time."""
    requested = dict(parameters or {})
    observation = requested.pop("observation", "terminal")
    at = requested.pop("tau", None)
    if observation not in ("terminal", "snapshot") or observation == "terminal" and at is not None:
        raise ValueError("population_micro selects terminal states or an explicit snapshot tau")
    if observation == "snapshot" and at is None:
        raise ValueError("population_micro snapshot plotting requires tau")
    epsilons = {float(row["epsilon"]) for row in tables[STRUCTURE]}
    requested.setdefault("epsilon", .4 if .4 in epsilons else next(iter(epsilons), .4))

    def selected(row):
        return row["observation"] == observation and (
            at is None or np.isclose(float(row["tau"]), at)
        ) and all(row.get(name) == value for name, value in requested.items())

    structure = [row for row in tables[STRUCTURE] if selected(row)]
    variation = [row for row in tables[VARIATION] if selected(row)]
    if not structure or not variation:
        raise ValueError("population_micro has no complete recorded cohort at the selected observation")
    fixed = ("epsilon", "ratio", "alpha", "degree", "recommendations", "bins", "dt", "horizon", "opinion_tolerance")
    ambiguous = [name for name in fixed if len({row.get(name) for row in structure}) > 1]
    if ambiguous:
        raise ValueError("population_micro mixes scientific settings; select " + ", ".join(ambiguous))
    indices = [i for i, kernel in enumerate(KERNELS) if any(
        (row["recommender"], row["steepness"]) == kernel for row in structure
    )]
    if not indices:
        raise ValueError("population_micro has no recognized recommendation laws")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.0), layout="constrained")

    def series(rows, metric, index, rule):
        recommender, steepness = KERNELS[index]
        values = sorted([row for row in rows if row["metric"] == metric and row["dynamics"] == rule
                         and row["recommender"] == recommender and row["steepness"] == steepness],
                        key=lambda row: row["population"])
        populations = [row["population"] for row in values]
        if len(set(populations)) != len(populations):
            raise ValueError("population_micro has multiple producer cohorts; select producer_cohort")
        return populations, values

    for row, (scalar, cdf) in enumerate((("opinion_variance", "node_cdf"), ("excess_concordance", "edge_cdf"))):
        for index in indices:
            for rule, style in zip(RULES, ("-", "--")):
                ns, values = series(structure, scalar, index, rule)
                if values:
                    axes[row, 0].plot(ns, [value["mean"] for value in values], "o" + style,
                                      color=COLORS[index], ms=3, lw=.9)
                    axes[row, 0].fill_between(ns, [value["lower"] for value in values],
                                              [value["upper"] for value in values], color=COLORS[index], alpha=.12)
                ns, values = series(variation, cdf, index, rule)
                for column, component in enumerate(("process_variance", "initial_variance_corrected"), start=1):
                    if values:
                        axes[row, column].plot(ns, [value[component] for value in values], "o" + style,
                                               color=COLORS[index], ms=3, lw=.9)
                        axes[row, column].fill_between(ns, [value[component + "_loio_min"] for value in values],
                                                       [value[component + "_loio_max"] for value in values],
                                                       color=COLORS[index], alpha=.12)
        axes[row, 0].axhline(1e-4 if row == 0 else 0, color=".45", ls=":", lw=.8)
        for axis in axes[row, 1:]:
            axis.set_yscale("symlog", linthresh=1e-5)
            axis.axhline(0, color=".6", lw=.6)
    for column, title in enumerate(("Collective structure", "Process variance W", "Initial variation I")):
        axes[0, column].set_title(title, fontsize=8)
    axes[0, 0].set_ylabel("Continuous opinion variance", fontsize=8)
    axes[1, 0].set_ylabel("Excess concordance", fontsize=8)
    for row, label in enumerate(("Node CDF", "Joint edge CDF")):
        for axis in axes[row, 1:]:
            axis.set_ylabel(label, fontsize=8)
    populations = sorted({row["population"] for row in structure})
    for index, axis in enumerate(axes.flat):
        axis.set_xscale("log", base=2)
        axis.set_xticks(populations, [f"{n:g}" for n in populations])
        axis.tick_params(labelsize=7)
        axis.grid(alpha=.15, lw=.5)
        axis.spines[["top", "right"]].set_visible(False)
        axis.text(0, 1.14, f"({chr(97 + index)})", transform=axis.transAxes, fontsize=8)
    for axis in axes[1]:
        axis.set_xlabel("Population N", fontsize=8)
    handles = [Line2D([], [], color=COLORS[index], ls=style,
                      label=f"{LABELS[index]} / {'HK' if rule == 'hk' else 'Deffuant'}")
               for index in indices for rule, style in zip(RULES, ("-", "--"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    timing = ("Each process is evaluated at its own actual terminal step; terminal times can differ. "
              if observation == "terminal" else f"All processes were observed at tau={at:g}; absent later snapshots are excluded from summaries. ")
    caption = (
        f"Microscopic population ensembles at epsilon={requested['epsilon']:g}. " + timing
        + "Rows show node and edge observables. Columns show structure, within-initial-state process variance W, "
        "and corrected between-initial-state variation I. Structure bands are exploratory 95% whole-initial-group "
        "bootstrap intervals; W/I bands are leave-one-initial-out sensitivity ranges, not confidence intervals. "
        "Signed estimates are retained. No mesoscopic prediction enters these statistics."
    )
    name = "population_micro"
    save(fig, output / name)
    plt.close(fig)
    (output / (name + ".txt")).write_text(caption + "\n", encoding="utf-8")
    return {"files": [name + suffix for suffix in (".pdf", ".png", ".txt")], "caption": caption,
            "observation": observation, "tau": at, "parameters": requested,
            "populations": populations, "recommendations": [LABELS[index] for index in indices],
            "terminal_step_range": [min(row["minimum_step"] for row in structure),
                                    max(row["maximum_step"] for row in structure)]}
