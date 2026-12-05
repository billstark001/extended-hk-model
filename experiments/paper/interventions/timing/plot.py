"""Analyze and render the independently initialized intervention timing study."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from common.io.json import atomic_json
from common.plotting import setup_paper_params
from ehk.analysis.storage import write_table
from ehk.domain import TimingSummary, parse_binding, rows_frame, to_wire
from ehk.plotting import effects
from experiments.paper.interventions.timing import analysis
from experiments.paper.interventions.timing.labels import label


def plot_scope(sample, contrasts, destination, *, title, setting="all", repost="all"):
    destination.mkdir(parents=True, exist_ok=True)
    effects.plot_effects(contrasts[contrasts["control"] == "fixed"], destination, ("state",),
        stem="state_minus_fixed", setting=setting, repost=repost, title=title, label=label)
    effects.plot_categories(sample, destination, ("hold", "always_structure", "fixed", "state"),
                            stem="outcomes", title=title, label=label)


def analyze(directory, output, *, make_figures=True):
    directory, output = Path(directory), Path(output)
    created_at = datetime.now(timezone.utc).isoformat()
    plan, records = analysis.read_study(directory)
    if not records:
        raise ValueError(f"no completed timing records at {directory}")
    path = directory / "runtime/binding.json"
    binding = parse_binding(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else None
    runs, trajectories = analysis.study_tables(plan, records, binding=binding)
    if runs.empty:
        raise ValueError("completed timing records contain no policy arms")
    contrasts = analysis.contrast_table(runs)
    coverage_rows = analysis.coverage_by_setting(plan, records)
    coverage = rows_frame(coverage_rows).drop(columns="stages")
    complete_ids = analysis.completed_cell_task_ids(plan, records)
    completed = analysis.completed_task_ids(plan, records)
    complete_runs = runs[runs["task_id"].isin(complete_ids)]
    complete_contrasts = analysis.contrast_table(complete_runs) if not complete_runs.empty else pd.DataFrame()
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (("runs", runs), ("trajectories", trajectories), ("contrasts", contrasts),
                         ("coverage", coverage), ("complete_cell_contrasts", complete_contrasts)):
        write_table(output, f"{name}.csv.gz", table)
        table.to_csv(output / f"{name}.csv", index=False)
    report = effects.analysis_report(directory, plan, records, binding, coverage_rows, coverage,
                                     complete_ids, completed, created_at, output=output)
    report.latest_fallback_count = int(((runs["arm"] == "state") & runs["switch_fallback"]).sum())
    primary = contrasts[(contrasts["control"] == "fixed") & (contrasts["setting"] == "all")
                        & (contrasts["metric"] == "separation_change")]
    if not primary.empty:
        row = primary.iloc[0]
        report.primary_outcome = TimingSummary(metric="end_separation", contrast="state minus fixed", n=int(row["n"]),
            mean=float(row["mean"]) if pd.notna(row["mean"]) else None,
            lo=float(row["lo"]) if pd.notna(row["lo"]) else None, hi=float(row["hi"]) if pd.notna(row["hi"]) else None)
    if make_figures:
        setup_paper_params()
        effects.plot_coverage(coverage, output)
        for (sensitivity, epsilon, history), sample in runs.groupby(["sensitivity", "epsilon", "history"]):
            destination = output / f"{sensitivity}_e{round(100 * epsilon):02}_kh{int(history)}"
            mask = ((contrasts["sensitivity"] == sensitivity) & (contrasts["epsilon"] == epsilon)
                    & (contrasts["history"] == history))
            for (setting, repost), cell in sample.groupby(["setting", "repost"]):
                row = coverage[(coverage["setting"] == setting) & (coverage["repost"] == repost)].iloc[0]
                title = (f"α={row['influence']:g}, q={row['rewiring']:g}, p={repost:g}, "
                         f"ε={epsilon:g}, history={int(history)} | {cell['task_id'].nunique()}/{int(row['planned'])} tasks")
                plot_scope(cell, contrasts[mask & (contrasts["setting"] == setting) & (contrasts["repost"] == repost)],
                           destination / f"{setting}_p{round(100 * repost):02}", title=title, setting=setting, repost=repost)
            pooled = sample[sample["task_id"].isin(complete_ids)]
            if not pooled.empty:
                selected = complete_contrasts[(complete_contrasts["sensitivity"] == sensitivity)
                    & (complete_contrasts["epsilon"] == epsilon) & (complete_contrasts["history"] == history)]
                count = len(pooled[["setting", "repost"]].drop_duplicates())
                plot_scope(pooled, selected, destination / "complete_cells",
                    title=f"{effects.measurement_label(pooled)} | {count} complete cells, {pooled['task_id'].nunique()} tasks")
    atomic_json(output / "coverage.json", to_wire(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args(argv)
    analyze(args.dataset, args.output or args.dataset / "analysis", make_figures=not args.tables_only)


if __name__ == "__main__":
    main()
