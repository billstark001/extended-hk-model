"""Render the finite-step channel comparison from authenticated offline analysis."""

from pathlib import Path

import matplotlib.pyplot as plt

from common.io.json import atomic_json, sha
from common.plotting.figures import save

from .channel_diagnostics import read_analysis
from .figure_style import publication_style


def plot(directory, output=None):
    directory = Path(directory)
    output = Path(output) if output else directory / "figures"
    summary, rows, curves, manifest = read_analysis(directory)
    colors = {"fixed": ".15", "moving": "#166da8"}
    styles = {"fixed": "-", "moving": "--"}
    labels = {"fixed": "Fixed", "moving": "Moving"}
    fixed = next(row for row in summary["representatives"] if row["method"] == "fixed")
    with plt.rc_context(publication_style()):
        fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), layout="constrained")
        ax = axes[0]
        any_increase = any(row["positive_energy_steps"] for row in rows)
        for method, marker in (("fixed", "o"), ("moving", "s")):
            selected = [row for row in rows if row["method"] == method and row["positive_energy_steps"]]
            ax.scatter([row["drawup_fraction"] * 100 for row in selected],
                       [row["longest_positive_run_tau"] for row in selected],
                       s=12, marker=marker, color=colors[method], label=labels[method], linewidth=.4)
            example = next(row for row in summary["representatives"] if row["method"] == method)
            if example["positive_energy_steps"]:
                ax.scatter([example["drawup_fraction"] * 100], [example["longest_positive_run_tau"]],
                           s=35, facecolors="none", edgecolors=colors[method], linewidth=.65, zorder=3)
        ax.set(xscale="log", yscale="log", xlabel=r"Maximum rise $D_\uparrow$ ($\%$)",
               ylabel=r"Longest rising interval $\Delta\tau$", title="Amplitude and persistence")
        if not any_increase:
            ax.set(xlim=(1e-6, 10), ylim=(.01, max(.02, summary["horizon_tau"])))
            ax.text(.5, .5, "No recorded increase", transform=ax.transAxes, ha="center", fontsize=7)
        ax.legend(frameon=False, loc="upper left", handletextpad=.4)
        ax = axes[1]
        for method in colors:
            ax.plot(curves[method + "_tau"], curves[method + "_energy_fraction"],
                    color=colors[method], ls=styles[method], label=labels[method])
        ax.set(xlim=(0, summary["horizon_tau"]), ylim=(0, 1.02), xlabel=r"$\tau$",
               ylabel=r"$U_E(\tau)/U_E(0)$", title="Deffuant Opinion4")
        ax.text(.96, .9, r"$\epsilon=.2$, $r=10$", transform=ax.transAxes, ha="right", fontsize=7)
        ax = axes[2]
        if fixed["positive_energy_steps"]:
            for name, label, color in (("edge_energy", r"$\Delta U_E$", ".15"),
                                       ("budget_rewire", r"$\Delta\sum R_n$", "#166da8"),
                                       ("budget_motion", r"$\Delta\sum M_n$", "#bd4e19")):
                ax.plot(curves["fixed_window_tau"], curves["fixed_window_" + name + "_percent"],
                        label=label, color=color)
            ax.legend(frameon=False, loc="upper left", handlelength=1.2, handletextpad=.4)
        else:
            ax.text(.5, .5, "No recorded increase", transform=ax.transAxes, ha="center", fontsize=7)
        ax.axhline(0, lw=.4, color=".5")
        ax.set(xlabel=r"$\tau$", ylabel=r"Change ($\%$ of $U_E(0)$)", title="Fixed-grid rising interval")
        for i, ax in enumerate(axes):
            ax.text(-.04, 1.06, f"({chr(97 + i)})", transform=ax.transAxes, fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.12, linewidth=.4)
        save(fig, output / "channel_diagnostics")
    begin, end = fixed["drawup_start_tau"], fixed["drawup_end_tau"]
    caption = (
        "Finite-step edge-energy responses for fixed and moving B241 representations. "
        "(a) Trajectories with at least one increment above 1e-12 E_star, shown by their maximum "
        "drawup relative to their own initial energy and longest consecutive above-threshold rising interval; "
        "open rings identify the example in (b). (b) Raw edge-energy histories, divided by initial energy, "
        "for Deffuant Opinion4 at epsilon=R=.2 and r=10. "
        + (f"(c) Fixed-grid cumulative budgets measured from tau={begin:g} to {end:g}, the observed "
           "maximum-drawup interval. All changes are divided by the fixed initial edge energy. "
           "The positive post-replacement term exceeds the negative replacement term during this interval. "
           if fixed["positive_energy_steps"] else "(c) No positive drawup was recorded for the fixed example. ")
        + "For moving traces the post-replacement term also includes common-support compression.\n"
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "channel_diagnostics.txt").write_text(caption, encoding="utf-8")
    atomic_json(output / "channel_diagnostics_manifest.json", {
        "schema": 1, "analysis_manifest_sha256": sha(directory / "analysis_manifest.json"),
        "analysis_products": manifest["products"], "renderer_sha256": sha(Path(__file__)),
        "figure_files": {name: sha(output / name) for name in (
            "channel_diagnostics.pdf", "channel_diagnostics.png", "channel_diagnostics.txt",
        )}, "fixed_window": {
            "start_tau": begin, "end_tau": end,
            **{name: float(curves["fixed_window_" + name + "_percent"][-1])
               for name in ("edge_energy", "budget_rewire", "budget_motion")},
        },
    })
    return output / "channel_diagnostics.pdf"
