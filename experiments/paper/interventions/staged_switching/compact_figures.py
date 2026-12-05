"""Compact staged-intervention figures from authenticated, exported observations.

Prepare inputs with ``staged_switching.manuscript prepare --bundle ...`` first.
This renderer reads only its portable plot_data.json, never a simulator or raw
trajectory database. The historical manuscript renderer remains unchanged.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.stats import t

from common.io.json import atomic_json, sha
from common.io.references import portable_path, resolve_path
from common.plotting import PAPER_WIDTH, setup_paper_params
from common.plotting.files import save_figure
from ehk.domain import to_wire
from experiments.paper.figure_inputs import read_plot_data
from experiments.paper.interventions.staged_switching.figure_models import parse_specifications

POSTS = (0.0, 0.1, 0.25)
STAGES = ("early", "middle", "late")
BRIDGE_SETTINGS = ((0.01, 0.10), (0.03, 0.30))
COLORS = ("#0072B2", "#D55E00")
CASE_COLORS = {"hold": "#777777", "middle_switch": "#0072B2", "late_switch": "#D55E00", "bridge": "#009E73"}
CASE_MARKERS = {"hold": "s", "middle_switch": "o", "late_switch": "^", "bridge": "D"}
METRICS = ("separation", "excess_concordance")
WIDTH = PAPER_WIDTH * 11 / 12


def _style():
    setup_paper_params()
    plt.rcParams.update({
        "font.size": 13.5,
        "axes.labelsize": 13.5,
        "axes.titlesize": 13.5,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "legend.fontsize": 12,
        "svg.fonttype": "none",
    })


def _decorate(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.85", ls="--", alpha=.5, linewidth=.7)


def _save(fig, output, name):
    fig.set_dpi(300)
    fig.canvas.draw()
    files = {}
    for suffix in ("pdf", "png", "svg"):
        dest = output / "figures" / (name + "." + suffix)
        dest.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, dest, dpi=300, bbox_inches="tight", metadata={"Creator": "EHK compact staged-intervention renderer"})
        files[dest.relative_to(output).as_posix()] = sha(dest)
    plt.close(fig)
    return files


def policy_figure(specs, output):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 4.6), sharey=True)
    fig.subplots_adjust(left=.13, right=.895, bottom=.14, top=.90, wspace=.08)
    numbers = []
    for col, (ax, repost) in enumerate(zip(axes, POSTS)):
        spec = specs.panels[f"policy_p{round(100 * repost):02}"]
        assert len(spec.settings) == 9
        matrix = np.empty((9, 3))
        for row, (alpha, q) in enumerate(spec.settings):
            for stage_index, stage in enumerate(STAGES):
                values = [v.delta_separation for v in spec.rows
                          if v.influence == alpha and v.rewiring == q and v.stage == stage]
                assert len(values) == 16, (alpha, q, repost, stage, len(values))
                mean = float(np.mean(values))
                matrix[row, stage_index] = mean
                numbers.append(dict(alpha=alpha, q=q, p=repost, stage=stage, n=16, mean=mean))
        assert np.max(np.abs(matrix)) <= .4
        image = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -.4, .4))
        for row, stage_index in np.ndindex(matrix.shape):
            value = matrix[row, stage_index]
            label = "0.000" if abs(value) < .0005 else f"{value:+.3f}"
            ax.text(stage_index, row, label, ha="center", va="center", fontsize=11.5,
                    color="white" if abs(value) > .22 else "black")
        # Keep all nine settings, with separators around the equal-parameter row.
        for boundary in (3.5, 4.5):
            ax.axhline(boundary, color="0.45", lw=.85)
        ax.set(xticks=range(3), xticklabels=("Early", "Middle", "Late"),
               yticks=range(9), yticklabels=[f"({a:g}, {q:g})" for a, q in spec.settings])
        ax.set_title(f"({chr(97 + col)}) $p={repost:g}$", loc="left")
        if not col:
            ax.set_ylabel(r"$(\alpha,q)$")
        ax.tick_params(length=0, pad=7)
    cax = fig.add_axes([.915, .18, .016, .67])
    fig.colorbar(image, cax=cax, label=r"Mean $\Delta P$: switch $-$ hold", ticks=np.linspace(-.4, .4, 5))
    return _save(fig, output, "staged_policy_effects"), numbers


def _mean_interval(values):
    values = np.asarray(values, dtype=float)
    assert len(values) == 16 and np.isfinite(values).all()
    mean = float(values.mean())
    radius = float(t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean - radius, mean + radius


def bridge_figure(specs, output):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.65))
    fig.subplots_adjust(left=.08, right=.985, bottom=.27, top=.90, wspace=.40)
    metrics = ("delta_separation", "delta_excess", "dose")
    labels = (r"$\Delta P$: bridge $-$ switch", r"$\Delta E$: bridge $-$ switch", "Inserted slots\nper 1,000 agent-updates")
    statistics = []
    for panel_index, (ax, metric, ylabel) in enumerate(zip(axes, metrics, labels)):
        limits = [0.0]
        for setting_index, setting in enumerate(BRIDGE_SETTINGS):
            rows = specs.panels[f"bridge_{setting_index}_{metric}"].rows
            assert {(v.influence, v.rewiring) for v in rows} == {setting}
            estimates, lower, upper = [], [], []
            for repost in POSTS:
                cell = [v for v in rows if v.repost == repost]
                assert len(cell) == 16 and all(v.bridge_shown > 0 for v in cell)
                values = [(1000 * v.bridge_shown / v.updates if metric == "dose" else getattr(v, metric)) for v in cell]
                mean, lo, hi = _mean_interval(values)
                estimates.append(mean)
                lower.append(lo)
                upper.append(hi)
                statistics.append(dict(alpha=setting[0], q=setting[1], p=repost, metric=metric,
                                       n=len(cell), with_insertion=sum(v.bridge_shown > 0 for v in cell),
                                       mean=mean, ci95_low=lo, ci95_high=hi))
            x = np.arange(3) + (setting_index - .5) * .07
            y = np.asarray(estimates)
            ax.errorbar(x, y, yerr=np.vstack((y - lower, upper - y)),
                        color=COLORS[setting_index], marker=("o", "s")[setting_index],
                        ls=("-", "--")[setting_index], lw=1.4, ms=5, capsize=3,
                        elinewidth=.9, capthick=.9)
            limits.extend(lower + upper)
        low, high = min(limits), max(limits)
        padding = max((high - low) * .14, .005 if metric != "dose" else 5)
        ax.set(xticks=range(3), xticklabels=("0", ".10", ".25"), xlim=(-.2, 2.2),
               ylim=(low - padding, high + padding), xlabel=r"Repost probability $p$", ylabel=ylabel)
        ax.set_title(f"({chr(97 + panel_index)})", loc="left")
        ax.axhline(0, color=".55", lw=.8)
        _decorate(ax)
    handles = [Line2D([], [], color=COLORS[i], marker=("o", "s")[i], ls=("-", "--")[i],
                      label=rf"$(\alpha,q)=({a:g},{q:g})$") for i, (a, q) in enumerate(BRIDGE_SETTINGS)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .005), ncol=2, frameon=False)
    omitted = []
    for index in (2, 3):
        rows = specs.panels[f"bridge_{index}_delta_separation"].rows
        assert len(rows) == 48
        omitted.extend(rows)
    inserted = [v for v in omitted if v.bridge_shown > 0]
    assert len(inserted) == 1 and all(v.delta_separation == 0 and v.delta_excess == 0 for v in omitted if v.bridge_shown == 0)
    summary = dict(tasks=len(omitted), with_insertion=len(inserted), zero_insertion=len(omitted) - len(inserted),
                   nonzero_pairs=[to_wire(v) for v in inserted])
    return _save(fig, output, "staged_bridge_effects"), statistics, summary


def _joined_hold(first, second):
    observations = dict(zip(first.step, first.value))
    duplicate_steps = set(first.step) & set(second.step)
    assert duplicate_steps
    for step, value in zip(second.step, second.value):
        if step in observations:
            assert observations[step] == value, (step, observations[step], value)
        observations[step] = value
    steps = sorted(observations)
    return steps, [observations[step] for step in steps]


def case_figure(specs, output):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.6), sharey=True)
    fig.subplots_adjust(left=.075, right=.985, bottom=.31, top=.87, wspace=.14)
    records = []
    for panel_index, ax in enumerate(axes):
        for metric_index, metric in enumerate(METRICS):
            if panel_index == 0:
                middle = specs.panels[f"case_rescue_middle_{metric}"]
                late = specs.panels[f"case_rescue_late_{metric}"]
                assert middle.task_id == late.task_id and middle.checkpoint == 64 and late.checkpoint == 256
                steps, values = _joined_hold(middle.arms["hold"], late.arms["hold"])
                curves = [("hold", steps, values)]
                for strategy, panel, arm in (("middle_switch", middle, "switch"), ("late_switch", late, "switch"), ("bridge", late, "bridge")):
                    curve = panel.arms[arm]
                    curves.append((strategy, curve.step, curve.value))
                assert late.arms["hold"] == late.arms["switch"]
            else:
                middle = specs.panels[f"case_reversal_middle_{metric}"]
                curves = [(strategy, middle.arms[arm].step, middle.arms[arm].value)
                          for strategy, arm in (("hold", "hold"), ("middle_switch", "switch"))]
            for strategy, steps, values in curves:
                marker_offset = (2 * list(CASE_COLORS).index(strategy) + metric_index) % 8
                # All strategies use the same metric-specific line pattern.
                # Staggered markers identify coincident observations without offsets.
                ax.plot(steps, values, color=CASE_COLORS[strategy], ls="-" if metric_index == 0 else "--",
                        lw=2.4 if strategy == "hold" else 1.55, marker=CASE_MARKERS[strategy],
                        markevery=(marker_offset, 8), ms=4.6,
                        markerfacecolor=CASE_COLORS[strategy] if metric_index == 0 else "white",
                        markeredgewidth=.9, zorder=2 + list(CASE_COLORS).index(strategy))
                records.append(dict(panel=chr(97 + panel_index), metric=metric, strategy=strategy,
                                    steps=list(steps), values=list(values)))
        ax.set_ylim(-.03, 1.03)
        ax.set_xlabel("Simulation step")
        ax.set_title((r"(a) $(\alpha,q,p)=(.10,.01,.10)$, repeat 1" if panel_index == 0
                      else r"(b) $(\alpha,q,p)=(.10,.03,.10)$, repeat 2"), loc="left")
        ax.set_xlim((48, 784) if panel_index == 0 else (48, 592))
        ax.set_xticks((64, 256, 512, 768) if panel_index == 0 else (64, 256, 512))
        for checkpoint in ((64, 256) if panel_index == 0 else (64,)):
            ax.axvline(checkpoint, color=".80", lw=.7, ls=":", zorder=1)
        _decorate(ax)
    axes[0].set_ylabel(r"Index value ($P$, $E$)")
    handles = [Line2D([], [], color=CASE_COLORS[s], marker=CASE_MARKERS[s], ls="-", ms=4.6,
                      label=label) for s, label in (
        ("hold", "Keep OpinionM9"), ("middle_switch", "StructureM9 from step 64"),
        ("late_switch", "StructureM9 from step 256"), ("bridge", "StructureM9 + insertion from step 256"))]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .07), ncol=2,
               frameon=False, fontsize=11.5, columnspacing=1.6, handlelength=2.1)
    fig.legend(handles=[Line2D([], [], color=".25", ls="-", label=r"$P$"),
                        Line2D([], [], color=".25", ls="--", label=r"$E$")],
               loc="lower center", bbox_to_anchor=(.5, -.005), ncol=2, frameon=False)
    return _save(fig, output, "staged_intervention_cases"), records


def render(directory, output):
    data_path, wire = read_plot_data(directory)
    specs = parse_specifications(wire)
    assert specs.core_completed == specs.core_planned == 432
    assert specs.completed == specs.planned == 496
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _style()
    files, heatmap = policy_figure(specs, output)
    bridge_files, bridge, omitted = bridge_figure(specs, output)
    files.update(bridge_files)
    case_files, cases = case_figure(specs, output)
    files.update(case_files)
    atomic_json(output / "plotted_values.json", dict(policy=heatmap, bridge=bridge, cases=cases, omitted_bridge=omitted))
    atomic_json(output / "figure_manifest.json", dict(
        schema=1, reference_schema=2, profile="compact-staged-20261204",
        renderer=portable_path(__file__, base=output), renderer_sha256=sha(__file__),
        input=portable_path(data_path, base=output), input_sha256=sha(data_path), data_manifest_sha256=specs.data_manifest_sha256,
        source_dataset=portable_path(resolve_path(specs.source_dataset, base=data_path.parent), base=output),
        plan_fingerprint=specs.plan_fingerprint,
        core_tasks=432, sensitivity_tasks=64, panels=dict(policy=3, bridge=3, cases=2),
        heatmap_limits=[-.4, .4], bridge_intervals="95% Student t intervals across 16 paired task differences per cell; dose uses the same 16 tasks",
        categorical_p_positions=dict(zip(map(str, POSTS), range(3))),
        cases="P solid, E dashed; strategy encoded by color; all observations retain original absolute times and values; duplicate hold observations agree exactly",
        plotted_values_sha256=sha(output / "plotted_values.json"), files=files))
    return output / "figure_manifest.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True, help="Prepared plot_data.json from a staged bundle")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(render(args.directory, args.output))


if __name__ == "__main__":
    main()
