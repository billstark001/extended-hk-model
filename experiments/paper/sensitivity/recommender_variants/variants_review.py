"""Prepare and compose portable OpinionRandom factorial review figures."""

from common.statistics import student_t_mean_interval

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ehk.domain import parse_dataclass, read_plan, rows_frame, to_wire
from common.io.json import atomic_json, sha
from common.plotting import setup_paper_params
from ehk.metrics.pathway import PATHWAY_LABELS
from ehk.analysis import arms as shared_analysis
from ehk.analysis import bundle as shared_bundle
from ehk.analysis.storage import read_table, write_table
from ehk.plotting import effects as shared_plot

from experiments.paper.sensitivity.recommender_variants.analysis import FACTORIAL_CONTRASTS, FactorialSummary, factor_effects
from experiments.paper.sensitivity.recommender_variants import design as cfg
from experiments.paper.sensitivity.recommender_variants.labels import label, labels_for_rows
from experiments.paper.sensitivity.recommender_variants.figure_models import (
    FactorialObservation, MatchedContrast, MatchedCoverage, MatchedMean, ReviewLayout, ReviewPlotData, ReviewStratum,
)

SCHEMA = 2
FACTORS = tuple((zeta, noise) for zeta in cfg.ZETAS for noise in cfg.NOISES)
CONTRAST_LABELS = tuple(label(name) for name in FACTORIAL_CONTRASTS)
PATHWAY_COLORS = ("#377eb8", "#e41a1c", "#984ea3", "#4daf4a", "#ff7f00", "#aaaaaa", "#555555")


def _observation_rows(frame) -> tuple[FactorialObservation, ...]:
    return tuple(FactorialObservation(
        task_id=row.task_id, arm=row.arm, setting=row.setting, influence=row.influence, rewiring=row.rewiring,
        repost=row.repost, end_separation=row.end_separation, end_excess=row.end_excess, pathway=row.pathway,
    ) for row in frame.itertuples(index=False))


def _factorial_rows(frame) -> tuple[FactorialSummary, ...]:
    return tuple(FactorialSummary(
        sensitivity=row.sensitivity, epsilon=row.epsilon, history=row.history, setting=row.setting,
        repost=row.repost, stage=row.stage, contrast=row.contrast, metric=row.metric, n=int(row.n),
        mean=None if pd.isna(row.mean) else float(row.mean),
        lo=None if pd.isna(row.lo) else float(row.lo), hi=None if pd.isna(row.hi) else float(row.hi),
    ) for row in frame.itertuples(index=False))


def matched_factorial_runs(runs):
    """Use the same initial states for all fourteen main arms."""
    if runs.duplicated(["task_id", "arm"]).any():
        raise ValueError("duplicate task/arm observations")
    random = runs[(runs["recommender"] == "OpinionRandom") & runs["score_noise"].isin(cfg.NOISES)]
    if random.duplicated(["task_id", "zeta", "score_noise"]).any():
        raise ValueError("duplicate factorial configuration for one initial state")
    ids = {
        identifier for identifier, rows in random.groupby("task_id")
        if set(zip(rows["zeta"], rows["score_noise"])) == set(FACTORS)
        and set(cfg.main_arms()) <= set(runs.loc[runs["task_id"] == identifier, "arm"])
    }
    selected = runs[runs["task_id"].isin(ids)].copy()
    for _, rows in selected.groupby("task_id"):
        if any(rows[name].nunique(dropna=False) != 1 for name in ("start_separation", "start_excess")):
            raise ValueError("factorial arms have different initial pathway metrics")
    return selected


def _export_table(output, name, frame):
    write_table(output, name, frame)
    frame.to_csv(output / name, index=False)


def _write_matched_tables(output, matched, factorial):
    _export_table(output, "matched_runs.csv.gz", matched)
    _export_table(output, "matched_factorial.csv", factorial)
    means = []
    for scope, block in shared_analysis.analysis_strata(matched):
        for arm, rows in block.groupby("arm"):
            for metric in ("end_separation", "end_excess"):
                estimate = student_t_mean_interval(rows[metric])
                means.append(MatchedMean(
                    sensitivity=scope.sensitivity, epsilon=scope.epsilon, history=scope.history,
                    setting=scope.setting, repost=scope.repost, arm=arm, metric=metric,
                    n=estimate.n, mean=estimate.mean, lo=estimate.lo, hi=estimate.hi,
                ))
    _export_table(output, "matched_arm_means.csv", rows_frame(means, MatchedMean))
    strata = ["sensitivity", "epsilon", "history", "arm"]
    _export_table(output, "matched_outcome_counts.csv",
                  matched.groupby([*strata, "outcome"]).size().reset_index(name="n"))
    _export_table(output, "matched_pathway_counts.csv",
                  matched.groupby([*strata, "setting", "influence", "rewiring", "repost", "pathway"]).size().reset_index(name="n"))
    if "OpinionM9" in set(matched["arm"]):
        paired = pd.concat([
            shared_analysis.paired_effects(matched, arm, "OpinionM9").assign(arm=arm, control="OpinionM9")
            for arm in sorted(set(matched["arm"]) - {"OpinionM9"})
        ], ignore_index=True)
        _export_table(output, "paired_vs_m9.csv.gz", paired)
        summaries = []
        for scope, block in shared_analysis.analysis_strata(paired):
            for arm, rows in block.groupby("arm"):
                for metric in ("delta_separation", "delta_excess"):
                    estimate = student_t_mean_interval(rows[metric])
                    summaries.append(MatchedContrast(
                        sensitivity=scope.sensitivity, epsilon=scope.epsilon, history=scope.history,
                        setting=scope.setting, repost=scope.repost, arm=arm, control="OpinionM9", metric=metric,
                        n=estimate.n, mean=estimate.mean, lo=estimate.lo, hi=estimate.hi,
                    ))
        _export_table(output, "paired_vs_m9_summary.csv", rows_frame(summaries, MatchedContrast))


def prepare(bundle, output):
    """Authenticate local observations and preserve matched units and estimates."""
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    manifest = shared_bundle.read_bundle_manifest(bundle)
    plan = read_plan(bundle / "data/study/plan.json")
    if plan.profile != "recommender_variants":
        raise ValueError("factorial review requires a recommender_variants bundle")
    runs = read_table(bundle / "data/tables", "runs.csv.gz")
    matched = matched_factorial_runs(runs)
    if matched.empty:
        raise ValueError("no initial state has all fourteen main configurations")
    cfg.validate_plan(plan)
    arms = list(cfg.main_arms())
    labels = [labels_for_rows(matched)(arm) for arm in arms]
    factorial = factor_effects(plan, matched)
    strata = []
    for (sensitivity, epsilon, history), block in matched.groupby(["sensitivity", "epsilon", "history"]):
        mask = ((factorial["sensitivity"] == sensitivity) & (factorial["epsilon"] == epsilon)
                & (factorial["history"] == history))
        observations = block[block["arm"].isin(arms)]
        planned = sum(task.sensitivity == sensitivity
                      and task.metadata.HKParams.Tolerance == epsilon
                      and task.metadata.PostRetainCount == history for task in plan.tasks)
        strata.append(ReviewStratum(
            name=f"{sensitivity}_e{round(100 * epsilon):02}_kh{int(history)}",
            title=f"ε={epsilon:g}, history={int(history)}; {block['task_id'].nunique()}/{planned} matched tasks",
            observations=_observation_rows(observations),
            factorial=_factorial_rows(factorial[mask & factorial["metric"].isin(("separation_change", "excess_change"))]),
        ))
    output.mkdir(parents=True, exist_ok=True)
    _write_matched_tables(output, matched, factorial)
    data = ReviewPlotData(
        schema=SCHEMA, plan_fingerprint=plan.plan_fingerprint,
        bundle_manifest_sha256=sha(bundle / "data/manifest.json"),
        source_completed=manifest.completed, source_planned=len(plan.tasks),
        arms=tuple(arms), labels=tuple(labels), strata=tuple(strata),
        cohort="All fourteen main configurations completed for the same initial state; local diagnostic contrasts use only their planned representative tasks.",
    )
    atomic_json(output / "plot_data.json", to_wire(data))
    if not (output / "layout.json").exists():
        atomic_json(output / "layout.json", to_wire(ReviewLayout()))
    return MatchedCoverage(matched=int(matched["task_id"].nunique()), planned=len(plan.tasks))



def _summaries(data, scope, layout, destination):
    rows = rows_frame(scope.observations, FactorialObservation)
    fig, axes = plt.subplots(2, 2, figsize=layout.summary_size, constrained_layout=True)
    fig.suptitle(scope.title)
    for ax, metric, title in zip(axes[0], ("end_separation", "end_excess"),
                               ("(a) Endpoint separation", "(b) Endpoint excess concordance")):
        for index, arm in enumerate(data.arms):
            estimate = student_t_mean_interval(rows.loc[rows["arm"] == arm, metric])
            color = "#444444" if arm == "OpinionM9" else "#2171b5"
            ax.plot(index, estimate.mean, "o", color=color)
            if estimate.lo is not None:
                ax.vlines(index, estimate.lo, estimate.hi, color=color)
        ax.set(xticks=range(len(data.arms)), xticklabels=data.labels, title=title,
               ylabel="Mean P" if metric == "end_separation" else "Mean E")
        ax.axhline(0, color="0.7", lw=.7)
    ax = axes[1, 0]
    effects = rows_frame(scope.factorial, FactorialSummary)
    effects = effects[(effects["setting"] == "all") & (effects["repost"] == "all")
                      & (effects["metric"] == "separation_change")].set_index("contrast")
    ax.axvline(0, color="0.6", lw=.8)
    selected_contrasts = [name for name in FACTORIAL_CONTRASTS if name in effects.index]
    for index, contrast in enumerate(selected_contrasts):
        row = effects.loc[contrast]
        local = any(arm in cfg.local_arms() for arm, weight in FACTORIAL_CONTRASTS[contrast])
        color = "#d95f02" if local else "#2171b5"
        ax.plot(row["mean"], index, "o", color=color)
        if pd.notna(row["lo"]):
            ax.hlines(index, row["lo"], row["hi"], color=color)
    ax.set(yticks=range(len(selected_contrasts)), yticklabels=[f"{label(name)} (n={int(effects.loc[name, 'n'])})" for name in selected_contrasts], ylim=(len(selected_contrasts)-.5, -.5),
           xlabel="Paired ΔP and 95% t interval", title="(c) Factor effects on endpoint P")
    ax = axes[1, 1]
    balanced = rows[np.isclose(rows["influence"], rows["rewiring"])]
    bottom = np.zeros(len(data.arms))
    for pathway, color in zip(PATHWAY_LABELS, PATHWAY_COLORS):
        counts = np.array([int(((balanced["arm"] == arm) & (balanced["pathway"] == pathway)).sum())
                           for arm in data.arms])
        if counts.any():
            ax.bar(range(len(bottom)), counts, bottom=bottom, color=color, label=pathway.replace("_", " "))
            bottom += counts
    ax.set(xticks=range(len(bottom)), xticklabels=data.labels, ylabel="Number of tasks",
           title=f"(d) Pathways at α=q (n={balanced['task_id'].nunique()})")
    if balanced.empty:
        ax.text(.5, .5, "No matched α=q tasks", transform=ax.transAxes, ha="center")
    else:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, ["Same step" if name == "simultaneous" else name for name in labels],
                  fontsize=7, loc="upper center", ncol=min(3, len(labels)), frameon=False)
        ax.set_ylim(0, max(bottom) * 1.25)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 1]):
        ax.tick_params(axis="x", labelrotation=60)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    shared_plot._save_panel(fig, destination / f"{scope.name}_summary")


def _cells(scope, layout, destination):
    rows = rows_frame(scope.observations, FactorialObservation)
    settings = sorted(set(zip(rows["influence"], rows["rewiring"])))
    if len(settings) < 2:
        return
    reposts = sorted(rows["repost"].unique())
    effects = rows_frame(scope.factorial, FactorialSummary)
    effects = effects[(effects["setting"] != "all") & (effects["metric"] == "separation_change")]
    matrices = []
    counts = []
    selected_contrasts = [name for name in FACTORIAL_CONTRASTS if name in set(effects["contrast"])]
    if not selected_contrasts:
        return
    for contrast in selected_contrasts:
        local = any(arm in cfg.local_arms() for arm, weight in FACTORIAL_CONTRASTS[contrast])
        matrix = np.full((len(settings), len(reposts)), np.nan)
        count = np.zeros_like(matrix, dtype=int)
        for i, (influence, rewiring) in enumerate(settings):
            cells = rows[(rows["influence"] == influence) & (rows["rewiring"] == rewiring)]
            setting, = cells["setting"].unique()
            for j, repost in enumerate(reposts):
                ids = set(cells.loc[cells["repost"] == repost, "task_id"])
                sample = effects[(effects["contrast"] == contrast) & (effects["repost"] == repost)
                                 & (effects["setting"] == setting)]
                if len(ids):
                    if sample.empty and local:
                        continue
                    if len(sample) != 1 or int(sample.iloc[0]["n"]) != len(ids):
                        raise ValueError("cell contrast does not use its matched factorial cohort")
                    matrix[i, j], count[i, j] = sample.iloc[0]["mean"], len(ids)
        matrices.append(matrix)
        counts.append(count)
    limit = layout.cell_limit or max([.001, *(float(np.nanmax(np.abs(m))) for m in matrices if np.isfinite(m).any())])
    panel_rows = (len(matrices) + 3) // 3
    fig, axes = plt.subplots(panel_rows, 3, figsize=(layout.cell_size[0], max(layout.cell_size[1], panel_rows*3)), constrained_layout=True, squeeze=False)
    available_counts = np.unique(np.concatenate([count[count > 0] for count in counts]))
    common_count = int(available_counts[0]) if len(available_counts) == 1 else None
    note = f"n={common_count} paired repeats per cell" if common_count else "cell labels show mean and n"
    fig.suptitle(scope.title + " | " + note + " | dash: contrast not planned in that cell")
    for index, (ax, matrix, count, title) in enumerate(zip(axes.flat, matrices, counts, [label(name) for name in selected_contrasts])):
        shown = ax.imshow(matrix, vmin=-limit, vmax=limit, cmap=layout.cmap, aspect="auto")
        ax.set(xticks=range(len(reposts)), xticklabels=[f"p={p:g}" for p in reposts],
               yticks=range(len(settings)), yticklabels=[f"{a:g}, {q:g}" for a, q in settings],
               ylabel="α, q", title=f"({chr(97 + index)}) {title}")
        for i, j in np.ndindex(matrix.shape):
            if np.isfinite(matrix[i, j]):
                text = f"{matrix[i,j]:+.3f}" + (f"\nn={count[i,j]}" if common_count is None else "")
                ax.text(j, i, text, ha="center", va="center", fontsize=(layout.cell_annotation_size if layout.cell_annotation_size is not None else 6),
                        color="white" if abs(matrix[i,j]) > .65 * limit else "black")
            else:
                ax.text(j, i, "—", ha="center", va="center", fontsize=6, color=".6")
    for ax in list(axes.flat)[len(matrices):]:
        ax.set_axis_off()
    fig.colorbar(shown, ax=list(axes.flat)[:len(matrices)], label="Mean paired ΔP", shrink=.6)
    shared_plot._save_panel(fig, destination / f"{scope.name}_cells")


def compose(directory):
    """Render only saved plotting observations and the editable layout."""
    directory = Path(directory).resolve()
    data_wire = json.loads((directory / "plot_data.json").read_text(encoding="utf-8"))
    layout_wire = json.loads((directory / "layout.json").read_text(encoding="utf-8"))
    if data_wire.get("schema") != SCHEMA or layout_wire.get("schema") != SCHEMA:
        raise ValueError("unsupported factorial figure schema")
    data = parse_dataclass(ReviewPlotData, data_wire)
    layout = parse_dataclass(ReviewLayout, layout_wire)
    scopes = {scope.name: scope for scope in data.strata}
    selected = layout.strata if layout.strata is not None else tuple(scopes)
    if not selected or len(set(selected)) != len(selected) or set(selected) - scopes.keys():
        raise ValueError("layout must select distinct available strata")
    setup_paper_params()
    plt.rcParams.update({"font.size": layout.font_size, "axes.titlesize": layout.font_size,
                         "axes.labelsize": layout.font_size, "xtick.labelsize": layout.font_size,
                         "ytick.labelsize": layout.font_size, "figure.titlesize": layout.font_size + 1,
                         "svg.fonttype": "none"})
    destination = directory / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    for name in selected:
        scope = scopes[name]
        _summaries(data, scope, layout, destination)
        _cells(scope, layout, destination)
    rendered = {name + suffix for name in selected for suffix in ("_summary", "_cells")}
    atomic_json(directory / "figure_manifest.json", {
        "plot_data_sha256": sha(directory / "plot_data.json"), "layout_sha256": sha(directory / "layout.json"),
        "renderer_sha256": sha(Path(__file__)),
        "strata": selected,
        "files": {p.name: sha(p) for p in sorted(destination.iterdir())
                  if p.stem in rendered and p.suffix in (".png", ".pdf", ".svg")},
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--bundle", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    compose_parser = commands.add_parser("compose")
    compose_parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        print(json.dumps(to_wire(prepare(args.bundle, args.output))))
    else:
        compose(args.directory)


if __name__ == "__main__":
    main()
