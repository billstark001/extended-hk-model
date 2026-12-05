"""Write full-trajectory recommendation-family and factorial tables and figures."""

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from common.io.json import atomic_json, sha
from common.io.references import portable_path, resolve_path
from common.plotting import setup_paper_params
from ehk.analysis.bundle import read_bundle_manifest
from ehk.analysis.storage import read_table, table_fingerprint, write_table
from ehk.domain import AnalysisReport, ArmTotals, parse_binding, parse_dataclass, read_plan, rows_frame, to_wire
from ehk.plotting import effects as shared_plot
from experiments.paper.sensitivity.recommender_variants import design as cfg
from experiments.paper.sensitivity.recommender_variants.analysis import (
    FACTORIAL_CONTRASTS,
    completed_cell_task_ids,
    completed_task_ids,
    contrast_table,
    coverage_by_setting,
    factor_effects,
    read_study,
    study_tables,
    variant_arm_coverage,
)
from experiments.paper.sensitivity.recommender_variants.labels import label, labels_for_rows


def _plot_scope(sample, contrasts, destination, *, title, setting="all", repost="all", factorial=None):
    destination.mkdir(parents=True, exist_ok=True)
    arms = tuple(
        dict.fromkeys([*(policy for variants in cfg.VARIANTS.values() for policy in variants), *sample["arm"]])
    )
    shared_plot.plot_categories(sample, destination, arms, stem="outcomes", title=title, label=labels_for_rows(sample))
    same_family = contrasts["arm"].str.startswith("Opinion") == contrasts["control"].str.startswith("Opinion")
    within_family = contrasts[contrasts["control"].str.endswith("M9") & same_family]
    across_families = contrasts[
        contrasts["arm"].str.startswith("Opinion") & contrasts["control"].str.startswith("Structure")
    ]
    shared_plot.plot_effects(
        within_family,
        destination,
        [arm for arm in arms if not arm.endswith("M9")],
        stem="differences_from_m9",
        setting=setting,
        repost=repost,
        title=title,
        label=label,
    )
    shared_plot.plot_effects(
        across_families,
        destination,
        cfg.VARIANTS["Opinion"],
        stem="opinion_minus_structure",
        setting=setting,
        repost=repost,
        title=title,
        label=label,
    )
    shared_plot.plot_effects(
        contrasts[contrasts["control"] == "Random"],
        destination,
        arms,
        stem="differences_from_random",
        setting=setting,
        repost=repost,
        title=title,
        label=labels_for_rows(sample),
    )
    noise_controls = contrasts[
        (contrasts["arm"] == contrasts["control"] + "Noise0")
        & contrasts["control"].isin(("Opinion", "OpinionM9", "Structure", "StructureM9"))
    ]
    if not noise_controls.empty:
        shared_plot.plot_effects(
            noise_controls,
            destination,
            tuple(noise_controls["arm"].unique()),
            stem="ranked_noise_controls",
            setting=setting,
            repost=repost,
            title=title,
            label=labels_for_rows(sample),
        )
    if factorial is not None and (not factorial.empty):
        order = (
            list(FACTORIAL_CONTRASTS)
            if set(factorial.contrast) <= set(FACTORIAL_CONTRASTS)
            else list(dict.fromkeys(factorial.contrast))
        )
        shared_plot.plot_effects(
            factorial.rename(columns={"contrast": "arm"}),
            destination,
            order,
            stem="factor_effects",
            setting=setting,
            repost=repost,
            title=title,
            label=label,
        )


def _render(runs, contrasts, factorial, coverage, complete_contrasts, complete_factorial, complete_ids, output):
    setup_paper_params()
    shared_plot.plot_coverage(coverage, output)
    groups = runs.groupby(["sensitivity", "epsilon", "history"])
    for (sensitivity, epsilon, history), sample in groups:
        destination = output / f"{sensitivity}_e{round(100 * epsilon):02}_kh{int(history)}"
        common = (
            (contrasts["sensitivity"] == sensitivity)
            & (contrasts["epsilon"] == epsilon)
            & (contrasts["history"] == history)
        )
        for (setting, repost), cell in sample.groupby(["setting", "repost"]):
            ids = set(cell["task_id"])
            row = coverage[(coverage["setting"] == setting) & (coverage["repost"] == repost)].iloc[0]
            title = f"α={row['influence']:g}, q={row['rewiring']:g}, p={repost:g}, ε={epsilon:g}, history={int(history)} | {len(ids)}/{int(row['planned'])} tasks"
            title += f", {int(row['completed'])} complete"
            selected = contrasts[common & (contrasts["setting"] == setting) & (contrasts["repost"] == repost)]
            _plot_scope(
                cell,
                selected,
                destination / f"{setting}_p{round(100 * repost):02}",
                title=title,
                setting=setting,
                repost=repost,
                factorial=factorial[
                    (factorial["sensitivity"] == sensitivity)
                    & (factorial["epsilon"] == epsilon)
                    & (factorial["history"] == history)
                    & (factorial["setting"] == setting)
                    & (factorial["repost"] == repost)
                ],
            )
        pooled = sample[sample["task_id"].isin(complete_ids)]
        if pooled.empty:
            continue
        pooled_ids = set(pooled["task_id"])
        selected = complete_contrasts[
            (complete_contrasts["sensitivity"] == sensitivity)
            & (complete_contrasts["epsilon"] == epsilon)
            & (complete_contrasts["history"] == history)
        ]
        cell_count = len(pooled[["setting", "repost"]].drop_duplicates())
        title = f"{shared_plot.measurement_label(pooled)} | {cell_count} complete cells, {len(pooled_ids)} tasks"
        _plot_scope(
            pooled,
            selected,
            destination / "complete_cells",
            title=title,
            factorial=complete_factorial[
                (complete_factorial["sensitivity"] == sensitivity)
                & (complete_factorial["epsilon"] == epsilon)
                & (complete_factorial["history"] == history)
            ]
            if not complete_factorial.empty
            else complete_factorial,
        )
    return {
        path.relative_to(output).as_posix(): sha(path)
        for path in sorted(output.rglob("*"))
        if path.suffix in (".pdf", ".png")
    }


def analyze(directory: Path, output: Path, *, make_figures=True):
    directory = resolve_path(directory, base=Path.cwd())
    created_at = datetime.now(timezone.utc).isoformat()
    plan, records = read_study(directory)
    if not records:
        raise ValueError(f"no completed recommendation records at {directory}")
    study = plan.profile
    if study != cfg.STUDY:
        raise ValueError("recommender-variant analysis requires its own study profile")
    binding_path = directory / "runtime" / "binding.json"
    binding = parse_binding(json.loads(binding_path.read_text(encoding="utf-8"))) if binding_path.is_file() else None
    runs, trajectories = study_tables(plan, records, binding=binding)
    if runs.empty:
        raise ValueError("completed records contain no recommendation-policy arms")
    contrasts = contrast_table(runs)
    factorial = factor_effects(plan, runs)
    arm_coverage = variant_arm_coverage(plan, records, binding=binding)
    coverage_rows = coverage_by_setting(plan, records)
    coverage = rows_frame(coverage_rows).drop(columns="stages")
    complete_ids = completed_cell_task_ids(plan, records)
    completed = completed_task_ids(plan, records)
    complete_runs = runs[runs["task_id"].isin(complete_ids)]
    complete_contrasts = contrast_table(complete_runs) if not complete_runs.empty else pd.DataFrame()
    complete_factorial = factor_effects(plan, complete_runs) if not complete_runs.empty else pd.DataFrame()
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("runs", runs),
        ("trajectories", trajectories),
        ("contrasts", contrasts),
        ("coverage", coverage),
        ("complete_cell_contrasts", complete_contrasts),
    ):
        write_table(output, f"{name}.csv.gz", table)
        table.to_csv(output / f"{name}.csv", index=False)
    for name, table in (
        ("arm_coverage", arm_coverage),
        ("factor_effects", factorial),
        ("complete_cell_factor_effects", complete_factorial),
    ):
        write_table(output, f"{name}.csv.gz", table)
        table.to_csv(output / f"{name}.csv", index=False)
    report = shared_plot.analysis_report(
        directory, plan, records, binding, coverage_rows, coverage, complete_ids, completed, created_at, output=output
    )
    report.arms = tuple(
        (
            ArmTotals(arm=row.arm, planned=int(row.planned), completed=int(row.completed))
            for row in arm_coverage.groupby("arm")[["planned", "completed"]].sum().reset_index().itertuples(index=False)
        )
    )
    atomic_json(output / "coverage.json", to_wire(report))
    if make_figures:
        files = _render(
            runs, contrasts, factorial, coverage, complete_contrasts, complete_factorial, complete_ids, output
        )
        atomic_json(
            output / "render_manifest.json",
            dict(state="complete", source_plan=report.source_plan, renderer_sha256=sha(Path(__file__)), files=files),
        )
    return report


def render_bundle(bundle, output):
    """Render authenticated prepared tables without redecoding every raw observation."""
    bundle = resolve_path(bundle, base=Path.cwd())
    output = Path(output).resolve()
    data = bundle / "data"
    if output == bundle or output == data or data in output.parents or output in bundle.parents:
        raise ValueError("figure output must be separate from frozen bundle data")
    manifest = read_bundle_manifest(bundle)
    plan = read_plan(data / "study/plan.json")
    cfg.validate_plan(plan)
    tables = data / "tables"
    report = parse_dataclass(AnalysisReport, json.loads((tables / "coverage.json").read_text(encoding="utf-8")))
    if not report.complete or report.source_plan != plan.plan_fingerprint or manifest.completed != len(plan.tasks):
        raise ValueError("rendering prepared tables requires a complete matching bundle")
    names = (
        "runs",
        "contrasts",
        "factor_effects",
        "coverage",
        "complete_cell_contrasts",
        "complete_cell_factor_effects",
    )
    frames = [read_table(tables, name + ".csv.gz") for name in names]
    table_hashes = {name: table_fingerprint(tables, name + ".csv.gz") for name in names}
    if (output / "analysis.sqlite").is_file():
        if any(table_fingerprint(output, name + ".csv.gz") != digest for name, digest in table_hashes.items()):
            raise ValueError("existing analysis tables differ from the selected bundle")
    output.mkdir(parents=True, exist_ok=True)
    report = replace(
        report,
        source_directory=portable_path(resolve_path(manifest.observation_dataset, base=data), base=output),
        raw_root=portable_path(resolve_path(report.raw_root, base=tables), base=output),
    )
    atomic_json(output / "coverage.json", to_wire(report))
    runs, contrasts, factorial, coverage, complete_contrasts, complete_factorial = frames
    files = _render(
        runs, contrasts, factorial, coverage, complete_contrasts, complete_factorial, set(runs.task_id), output
    )
    result = dict(
        state="complete",
        source_plan=plan.plan_fingerprint,
        bundle_manifest_sha256=sha(data / "manifest.json"),
        table_fingerprints=table_hashes,
        renderer_sha256=sha(Path(__file__)),
        shared_renderer_sha256=sha(shared_plot.__file__),
        files=files,
    )
    atomic_json(output / "render_manifest.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?", help="Directory containing plan.json and analysis.sqlite")
    parser.add_argument(
        "--from-bundle", type=Path, help="Render authenticated prepared tables without recomputing analysis"
    )
    parser.add_argument(
        "--output", type=Path, help="Analysis destination, defaulting to the dataset's analysis directory"
    )
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="Export tables and provenance without rendering every parameter cell.",
    )
    args = parser.parse_args(argv)
    if args.from_bundle:
        if args.dataset is not None or args.tables_only or args.output is None:
            parser.error("--from-bundle requires --output and cannot be combined with a dataset or --tables-only")
        render_bundle(args.from_bundle, args.output)
        return
    if args.dataset is None:
        parser.error("dataset or --from-bundle required")
    analyze(args.dataset, args.output or args.dataset / "analysis", make_figures=not args.tables_only)


if __name__ == "__main__":
    main()
