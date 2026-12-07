"""Render pathway-stratified formation features from the canonical main scan.

The activity panels compare kh=0 for both algorithms. Two closure panels
separate PbS/SbP tendency groups and compare Structure kh0 with Opinion kh0/2/6.
This module reads saved measurements and uses the existing Figure 5 metrics;
it neither simulates nor computes a new state index.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from common.io.json import atomic_json
from common.plotting import setup_paper_params
from ehk.analysis.selection import read_statistics
from experiments.paper.main_scan.figure3 import output_manifest, sha, source_state, validate_source_snapshot
from experiments.paper.mechanisms.network_structure.grouped_summary import METRICS, _metrics

POLICIES = ("StructureM9", "OpinionM9")
POSTS = (0.0, 0.1, 0.25, 0.5)
COLORS = {"StructureM9": "#0072B2", "OpinionM9": "#D55E00"}
HISTORY_MARKERS = {0: "o", 2: "^", 6: "s"}
HISTORY_LINES = {0: "-", 2: (0, (4, 2)), 6: (0, (1, 1.8))}
FEATURE_METRICS = (*METRICS, "mean_rewire_step")
ACTIVITY_METRICS = ("rewiring_events", "mean_rewire_step", "normalized_rewiring_time", "subjective_index_auc")
ACTIVITY_DIVISORS = (1e3, 1, 1, 1)
ACTIVITY_LABELS = (
    r"Rewiring events ($10^3$)",
    "Mean event step",
    r"Mean event step / $t_a$",
    r"Formation AUC of $I_s$",
)
GROUP_LABELS = {"low": "PbS", "high": "SbP"}


def collect(rows, cutoff):
    observations = []
    for row in rows:
        if not row.name.startswith("s_grad"):
            continue
        if row.recsys_type not in POLICIES or row.repost_rate not in POSTS:
            raise ValueError("unexpected main-scan recommendation or repost probability")
        if row.pathway_integral is None or not np.isfinite(row.pathway_integral):
            raise ValueError("a main-scan run lacks its finite completed pathway index")
        observations.append(dict(
            origin=row.origin, policy=row.recsys_type, kh=row.post_retain_count,
            p=row.repost_rate, group="low" if row.pathway_integral < cutoff else "high",
            mean_rewire_step=row.event_step_mean,
            **_metrics(row),
        ))
    data = pd.DataFrame(observations)
    if data.empty:
        raise ValueError("no main-scan observations")
    summaries = []
    for (policy, kh, p, group), block in data.groupby(["policy", "kh", "p", "group"], sort=True):
        for metric in FEATURE_METRICS:
            values = pd.to_numeric(block[metric], errors="coerce").to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            summaries.append(dict(
                policy=policy, kh=int(kh), p=float(p), group=group, metric=metric,
                n_runs=len(block), n_observed=len(values),
                mean=float(values.mean()) if len(values) else None,
                population_std=float(values.std()) if len(values) else None,
            ))
    return data, pd.DataFrame(summaries)


def series(summary, *, policy, kh, group, metric):
    block = summary[
        (summary.policy == policy) & (summary.kh == kh) &
        (summary.group == group) & (summary.metric == metric)
    ].sort_values("p")
    if block.p.to_list() != list(POSTS) or not block.n_observed.gt(0).all():
        raise ValueError("a plotted curve lacks one or more observed repost strata")
    return block


def format_axis(axis):
    axis.set_xticks(range(4), ["0", "0.1", "0.25", "0.5"])
    axis.set_xlim(-0.22, 3.22)
    axis.grid(axis="y", linestyle="--", linewidth=.6, alpha=.35)
    axis.set_axisbelow(True)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))


def save(fig, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(stem.with_suffix(ext), dpi=220, facecolor="white")
    plt.close(fig)


def render_main(summary, output):
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.9))
    fig.subplots_adjust(left=.085, right=.985, top=.94, bottom=.24, wspace=.40, hspace=.32)
    for index, (axis, metric, divisor, label) in enumerate(zip(axes.flat, ACTIVITY_METRICS, ACTIVITY_DIVISORS, ACTIVITY_LABELS)):
        for policy_index, policy in enumerate(POLICIES):
            for group_index, group in enumerate(("low", "high")):
                block = series(summary, policy=policy, kh=0, group=group, metric=metric)
                x = np.arange(4) + (policy_index * 2 + group_index - 1.5) * .035
                color = COLORS[policy]
                y = block["mean"].to_numpy() / divisor
                sd = block.population_std.to_numpy() / divisor
                axis.errorbar(x, y, yerr=sd, color=color, alpha=.32, fmt="none", capsize=2.1, elinewidth=.8)
                axis.plot(x, y, color=color, linestyle="--" if group == "low" else "-",
                          marker="o", markersize=4.5, markerfacecolor="white" if group == "low" else color,
                          linewidth=1.45)
        format_axis(axis)
        axis.set_ylabel(label)
        axis.set_title(f"({chr(97 + index)})", loc="left", pad=5)
        if index >= 3:
            axis.set_xlabel(r"Repost probability $p$")
    closure_conditions = (("StructureM9", 0), ("OpinionM9", 0), ("OpinionM9", 2), ("OpinionM9", 6))
    for index, group in enumerate(("low", "high"), start=4):
        axis = list(axes.flat)[index]
        for condition_index, (policy, kh) in enumerate(closure_conditions):
            block = series(summary, policy=policy, kh=kh, group=group, metric="closed_triads")
            x = np.arange(4) + (condition_index - 1.5) * .035
            color = COLORS[policy]
            y, sd = block["mean"].to_numpy() / 1e4, block.population_std.to_numpy() / 1e4
            axis.errorbar(x, y, yerr=sd, color=color, alpha=.32, fmt="none", capsize=2.1, elinewidth=.8)
            axis.plot(x, y, color=color, linestyle=HISTORY_LINES[kh], marker=HISTORY_MARKERS[kh],
                      markersize=4.5, linewidth=1.45)
        format_axis(axis)
        axis.set_ylabel(r"Closed triads ($10^4$)")
        axis.set_xlabel(r"Repost probability $p$")
        axis.set_title(f"({chr(97 + index)}) {GROUP_LABELS[group]}", loc="left", pad=5)
    closure_axes = list(axes.flat)[4:]
    closure_limits = (min(a.get_ylim()[0] for a in closure_axes), max(a.get_ylim()[1] for a in closure_axes))
    for axis in closure_axes:
        axis.set_ylim(*closure_limits)
    activity_handles = [Line2D([], [], color=COLORS[p], marker="o", markerfacecolor="white" if g == "low" else COLORS[p],
                      linestyle="--" if g == "low" else "-",
                      label=f"{'Structure' if p == 'StructureM9' else 'Opinion'}, {GROUP_LABELS[g]}")
               for p in POLICIES for g in ("low", "high")]
    history_handles = [Line2D([], [], color=COLORS[policy], marker=HISTORY_MARKERS[kh], linestyle=HISTORY_LINES[kh],
                      label=rf"{'Structure' if policy == 'StructureM9' else 'Opinion'}, $k_h={kh}$")
                      for policy, kh in closure_conditions]
    fig.legend(handles=activity_handles, title="(a–d)", loc="lower center", ncols=2, frameon=False,
               bbox_to_anchor=(.29, .012), columnspacing=1.6, handlelength=2.5)
    fig.legend(handles=history_handles, title="(e, f)", loc="lower center", ncols=2, frameon=False,
               bbox_to_anchor=(.77, .012), columnspacing=1.5, handlelength=2.5)
    save(fig, output / "grad_index_interpret")



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, action="append", required=True)
    parser.add_argument("--origin", action="append", required=True)
    parser.add_argument("--analysis-id", action="append")
    parser.add_argument("--cutoff", type=float, default=.6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not np.isfinite(args.cutoff):
        raise ValueError("cutoff must be finite")
    before = source_state(args.database)
    rows = read_statistics(args.database, mode="gradation", origins=args.origin, analysis_id=args.analysis_id)
    data, summary = collect(rows, args.cutoff)
    output = args.output.resolve()
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "feature_summary.csv", index=False)
    setup_paper_params()
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 12.5, "axes.titlesize": 13,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11})
    render_main(summary, figures)
    after = source_state(args.database)
    # SQLite readers may update the transient SHM bookkeeping. Authenticate the
    # database bytes, using the same snapshot comparison as the Figure 3 reader.
    validate_source_snapshot(after, before, base=Path.cwd())
    atomic_json(output / "figure5_sources.json", dict(
        schema="ehk-formation-features-v3", source_before=before, source_after=after,
        source_unchanged=True, source_rows=len(data), source_origins=dict(Counter(data.origin)),
        analysis_ids=sorted({row.analysis_id for row in rows}), cutoff=args.cutoff,
        main_activity_history=0, main_activity_n=int(data.kh.eq(0).sum()), main_closure_n=len(data),
        main_closure_conditions=[dict(policy=p, kh=h) for p,h in (("StructureM9",0),("OpinionM9",0),("OpinionM9",2),("OpinionM9",6))],
        metric_definitions="existing grouped_summary._metrics plus saved event_step_mean; no new state measurements",
        summary="equal-run means and population SD within policy/kh/p/Iw strata",
        renderer_source=dict(path=str(Path(__file__).resolve()), sha256=sha(Path(__file__))),
        outputs=output_manifest([output / "feature_summary.csv", figures / "grad_index_interpret.pdf"], base=output),
    ))
    print(f"Rendered {len(data)} main-scan records; kh=0 activity panels n={int(data.kh.eq(0).sum())}")


if __name__ == "__main__":
    main()
