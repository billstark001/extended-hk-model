"""Figure 5 from versioned main-scan statistics, independent of a paper checkout.

Panels a-c retain kh=0 rewiring features. Panel d measures raw first attainment
of I_s=.8 among terminal multiple-peak runs at all four recommendation settings.
Panel e combines pathway-stratified terminal closure; the last slot is a legend.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from common.io.json import atomic_json
from common.plotting import setup_paper_params
from ehk.analysis.selection import read_statistics
from ehk.analysis.trajectories import first_threshold_attainment
from experiments.paper.main_scan.figure3 import output_manifest, sha, source_state, validate_source_snapshot

POLICIES = ("StructureM9", "OpinionM9")
POSTS = (0., .1, .25, .5)
COLORS = {"StructureM9": "#0072B2", "OpinionM9": "#D55E00"}
HISTORY_COLORS = {0: "#D55E00", 2: "#009E73", 6: "#7B3294"}
RECOMMENDATIONS = (("StructureM9", 0), ("OpinionM9", 0), ("OpinionM9", 2), ("OpinionM9", 6))
ACTIVITY = (("rewiring_events", 1e3, r"Rewiring events ($10^3$)"),
            ("mean_rewire_step", 1, "Mean event step"),
            ("normalized_rewiring_time", 1, r"Mean event step / $t_a$"))
FEATURE_METRICS = tuple(item[0] for item in ACTIVITY) + ("closed_triads",)
ATTAINMENT_METRIC = "first_attainment_is_0p8"
ATTAINMENT_THRESHOLD = .8


def collect(rows, cutoff):
    """Compute features and threshold times directly from saved observations."""
    if not np.isfinite(cutoff):
        raise ValueError("cutoff must be finite")
    observations = []
    for row in rows:
        if not row.name.startswith("s_grad"):
            continue
        if (row.recsys_type, row.post_retain_count) not in RECOMMENDATIONS or row.repost_rate not in POSTS:
            raise ValueError("unexpected main-scan recommendation/history or repost probability")
        if row.pathway_integral is None or not np.isfinite(row.pathway_integral):
            raise ValueError("a main-scan run lacks its finite completed pathway index")
        if row.last_opinion_peak_count is None or row.last_opinion_peak_count < 1:
            raise ValueError("a main-scan run lacks its terminal opinion-peak count")
        nonconsensus = row.last_opinion_peak_count >= 2
        attainment = first_threshold_attainment(row.x_indices, row.g_index, ATTAINMENT_THRESHOLD) if nonconsensus else None
        normalized = None
        if row.active_step is not None and row.active_step > 0 and row.event_step_mean is not None:
            normalized = row.event_step_mean / row.active_step
        observations.append(dict(
            origin=row.origin, name=row.name, policy=row.recsys_type, kh=row.post_retain_count,
            p=row.repost_rate, group="low" if row.pathway_integral < cutoff else "high",
            nonconsensus=nonconsensus, terminal_opinion_peaks=row.last_opinion_peak_count,
            rewiring_events=row.event_count, mean_rewire_step=row.event_step_mean,
            normalized_rewiring_time=normalized, closed_triads=row.triads,
            first_attainment_step=attainment.time if attainment else None,
            first_attainment_reached=attainment.reached if attainment else False,
            first_attainment_lower_step=attainment.lower_step if attainment else None,
            first_attainment_upper_step=attainment.upper_step if attainment else None,
        ))
    data = pd.DataFrame(observations)
    if data.empty:
        raise ValueError("no main-scan observations")
    summaries = []
    keys = ["policy", "kh", "p", "group"]
    for values, block in data.groupby(keys, sort=True):
        for metric in FEATURE_METRICS:
            numbers = pd.to_numeric(block[metric], errors="coerce").to_numpy(dtype=float)
            numbers = numbers[np.isfinite(numbers)]
            summaries.append(dict(
                **dict(zip(keys, values)), metric=metric,
                n_runs=len(block), n_observed=len(numbers),
                mean=float(numbers.mean()) if len(numbers) else None,
                population_std=float(numbers.std(ddof=0)) if len(numbers) else None,
            ))
    attainment_summaries = []
    for values, block in data[data.nonconsensus].groupby(keys, sort=True):
        numbers = block.loc[block.first_attainment_reached, "first_attainment_step"].to_numpy(dtype=float)
        attainment_summaries.append(dict(
            **dict(zip(keys, values)), metric=ATTAINMENT_METRIC, threshold=ATTAINMENT_THRESHOLD,
            n_runs=len(block), n_observed=len(numbers), n_unreached=len(block)-len(numbers),
            mean=float(numbers.mean()) if len(numbers) else None,
            population_std=float(numbers.std(ddof=0)) if len(numbers) else None,
        ))
    if not attainment_summaries:
        raise ValueError("no terminal multiple-peak runs for first-attainment comparison")
    return data, pd.DataFrame(summaries), pd.DataFrame(attainment_summaries)


def series(summary, policy, kh, group, metric):
    block = summary[(summary.policy == policy) & (summary.kh == kh)
                    & (summary.group == group) & (summary.metric == metric)].sort_values("p")
    if block.p.to_list() != list(POSTS) or not block.n_observed.gt(0).all():
        raise ValueError(f"Missing/duplicated feature stratum: {policy}/{kh}/{group}/{metric}")
    return block


def format_axis(axis):
    axis.set_xticks(range(4), ["0", "0.1", "0.25", "0.5"])
    axis.set_xlim(-.22, 3.22)
    axis.grid(axis="y", linestyle="--", linewidth=.6, alpha=.35)
    axis.set_axisbelow(True)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))


def render_main(summary, attainment_summary, output):
    setup_paper_params()
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 12.5, "axes.titlesize": 13,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10})
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.25))
    fig.subplots_adjust(left=.085, right=.985, top=.95, bottom=.135,
                        wspace=.40, hspace=.30)
    recorded = []
    for index, (metric, divisor, label) in enumerate(ACTIVITY):
        axis = axes.flat[index]
        for pi, policy in enumerate(POLICIES):
            for gi, group in enumerate(("low", "high")):
                block = series(summary, policy, 0, group, metric)
                x = np.arange(4) + (pi*2+gi-1.5)*.035
                y = block["mean"].to_numpy()/divisor
                sd = block.population_std.to_numpy()/divisor
                color = COLORS[policy]
                axis.errorbar(x, y, yerr=sd, color=color, alpha=.32, fmt="none",
                              capsize=2.1, elinewidth=.8)
                axis.plot(x, y, color=color, linestyle="--" if group == "low" else "-",
                          marker="o", markersize=4.5,
                          markerfacecolor="white" if group == "low" else color, linewidth=1.45)
                recorded.extend(dict(panel=chr(97+index), **row, plotted_value=row["mean"]/divisor)
                                for row in block.to_dict("records"))
        format_axis(axis)
        axis.set_ylabel(label)
        axis.set_title(f"({chr(97+index)})", loc="left", pad=5)

    axis = axes.flat[3]
    for ci, (policy, kh) in enumerate(RECOMMENDATIONS):
        for gi, group in enumerate(("low", "high")):
            block = attainment_summary[(attainment_summary.policy == policy) & (attainment_summary.kh == kh)
                             & (attainment_summary.group == group)].sort_values("p")
            if block.p.to_list() != list(POSTS) or not block.n_observed.gt(0).all():
                raise ValueError(f"Missing first-attainment observations for {policy}/kh={kh}/{group}")
            x = np.arange(4) + (ci*2+gi-3.5)*.035
            color = COLORS[policy] if policy == "StructureM9" else HISTORY_COLORS[kh]
            y = block["mean"].to_numpy()
            sd = block.population_std.to_numpy()
            lower_error = np.minimum(sd, y)
            face = "white" if group == "low" else color
            line = "--" if group == "low" else "-"
            axis.errorbar(x, y, yerr=np.stack((lower_error, sd)), color=color,
                          alpha=.25, fmt="none", capsize=2.1, elinewidth=.8)
            axis.plot(x, y, color=color, linestyle=line,
                      marker="o", markersize=4.5, markerfacecolor=face, linewidth=1.45)
            recorded.extend(dict(panel="d", **row, plotted_value=row["mean"],
                                 marker_face=face, line_color=color, line_style=line, marker="o",
                                 displayed_sd_lower=max(0., row["mean"]-row["population_std"]),
                                 displayed_sd_upper=row["mean"]+row["population_std"])
                            for row in block.to_dict("records"))
    format_axis(axis)
    axis.set_yscale("symlog", linthresh=100, linscale=.6, base=10)
    axis.set_ylim(0, 10000)
    axis.set_yticks([0, 100, 1000, 10000])
    axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axis.set_ylabel(r"Time to $I_s=0.8$ (steps)")
    axis.set_xlabel(r"Repost probability $p$")
    axis.set_title("(d) Non-consensual", loc="left", pad=5)
    axis = axes.flat[4]
    for ci, (policy, kh) in enumerate(RECOMMENDATIONS):
        for gi, group in enumerate(("low", "high")):
            block = series(summary, policy, kh, group, "closed_triads")
            x = np.arange(4) + (ci*2+gi-3.5)*.035
            color = COLORS[policy] if policy == "StructureM9" else HISTORY_COLORS[kh]
            y = block["mean"].to_numpy()/1e4
            sd = block.population_std.to_numpy()/1e4
            axis.errorbar(x, y, yerr=sd, color=color, alpha=.32, fmt="none",
                          capsize=2.1, elinewidth=.8)
            face = "white" if group == "low" else color
            axis.plot(x, y, color=color, linestyle="--" if group == "low" else "-",
                      marker="o", markerfacecolor=face,
                      markersize=4.5, linewidth=1.45)
            recorded.extend(dict(panel="e", **row, plotted_value=row["mean"]/1e4,
                                 marker_face=face, line_color=color,
                                 line_style="--" if group == "low" else "-", marker="o")
                            for row in block.to_dict("records"))
    format_axis(axis)
    axis.set_ylabel(r"Closed triads ($10^4$)")
    axis.set_xlabel(r"Repost probability $p$")
    axis.set_title("(e)", loc="left", pad=5)

    legend_axis = axes.flat[5]
    legend_axis.set_axis_off()
    color_handles = [Line2D([], [], color=COLORS[p] if p == "StructureM9" else HISTORY_COLORS[kh],
                           linewidth=1.8,
                           label=rf"{'Structure' if p == 'StructureM9' else 'Opinion'}, $k_h={kh}$")
                     for p, kh in RECOMMENDATIONS]
    color_legend = legend_axis.legend(handles=color_handles, title="Recommendation",
                                      loc="upper left", bbox_to_anchor=(0., 1.02),
                                      frameon=False, fontsize=10.5, title_fontsize=11,
                                      borderaxespad=0, handlelength=2.6, labelspacing=.35)
    legend_axis.add_artist(color_legend)
    pathway_handles = [Line2D([], [], color=".25", marker="o",
                             markerfacecolor="white" if g == "low" else ".25",
                             linestyle="--" if g == "low" else "-", label=label)
                       for g, label in (("low", "PbS"), ("high", "SbP"))]
    legend_axis.legend(handles=pathway_handles, title="Pathway (a–e)",
                                        loc="upper left", bbox_to_anchor=(0., .43),
                                        ncols=2, frameon=False, fontsize=10.5, title_fontsize=11,
                                        borderaxespad=0, handlelength=2.6, columnspacing=1.4)
    output.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = output/f"grad_index_interpret.{ext}"
        fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)
    return pd.DataFrame(recorded)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, action="append", required=True)
    parser.add_argument("--origin", action="append", required=True)
    parser.add_argument("--analysis-id", action="append")
    parser.add_argument("--cutoff", type=float, default=.6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    before = source_state(args.database)
    rows = read_statistics(args.database, mode="gradation", origins=args.origin, analysis_id=args.analysis_id)
    data, summary, attainment = collect(rows, args.cutoff)
    output = args.output.resolve()
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "feature_summary.csv", index=False)
    attainment.to_csv(output / "first_attainment_summary.csv", index=False)
    data[data.nonconsensus].to_csv(output / "first_attainment_runs.csv.gz", index=False)
    plotted = render_main(summary, attainment, figures)
    plotted.to_csv(output / "figure5_points.csv", index=False)
    after = source_state(args.database)
    validate_source_snapshot(after, before, base=Path.cwd())
    exported = [output / "feature_summary.csv", output / "first_attainment_summary.csv",
                output / "first_attainment_runs.csv.gz", output / "figure5_points.csv",
                figures / "grad_index_interpret.pdf", figures / "grad_index_interpret.png"]
    atomic_json(output / "figure5_sources.json", dict(
        schema="ehk-formation-features-v4", source_before=before, source_after=after,
        source_unchanged=True, source_rows=len(data), source_origins=dict(Counter(data.origin)),
        analysis_ids=sorted({row.analysis_id for row in rows}), cutoff=args.cutoff,
        main_activity_history=0, main_activity_n=int(data.kh.eq(0).sum()),
        main_closure_n=len(data), main_closure_conditions=[dict(policy=p, kh=h) for p,h in RECOMMENDATIONS],
        first_attainment=dict(threshold=ATTAINMENT_THRESHOLD, metric=ATTAINMENT_METRIC,
                              cohort="recorded terminal KDE opinion peaks >=2",
                              n_runs=int(data.nonconsensus.sum()),
                              n_reached=int(attainment.n_observed.sum()),
                              n_unreached=int(attainment.n_unreached.sum()),
                              estimate="first saved upcrossing with linear interpolation; raw simulation steps; no extrapolation",
                              summary="equal-run arithmetic means and population SD among observed attainers",
                              display="symlog; SD display lower extent clipped to zero; source SD unchanged"),
        panel_e="Both pathways combined; PbS dashed/open, SbP solid/filled; history only changes color",
        panel_f="Legend only",
        renderer_source=dict(path=str(Path(__file__).resolve()), sha256=sha(Path(__file__))),
        attainment_source=dict(path=str(Path(first_threshold_attainment.__code__.co_filename).resolve()),
                               sha256=sha(Path(first_threshold_attainment.__code__.co_filename))),
        outputs=output_manifest(exported, base=output),
    ))
    print(f"Rendered {len(data)} main-scan records; first-attainment cohort n={int(data.nonconsensus.sum())}")
    return dict(runs=len(data), first_attainment_runs=int(data.nonconsensus.sum()), output=str(output))


if __name__ == "__main__":
    main()
