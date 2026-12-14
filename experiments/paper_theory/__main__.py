"""Manuscript tasks, frozen-data figures and offline energy-slot fits."""

import argparse
import json
from math import isfinite
from pathlib import Path
from typing import cast

from common.experiments.lifecycle import Workflow
from common.experiments.plans import coverage, dataset_directory, read_plan
from common.runtime.concurrency import parse_concurrency

from .evidence.design import PROFILES
from .types import MainProfile


def positive_float(value):
    try:
        result = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a finite positive number") from error
    if not isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("plan", "run", "resume", "export", "analyze", "plot", "status", "fit-slot", "plot-slot", "illustrate")
    )
    p.add_argument("--illustration", choices=("all", "finite-exposure", "rewiring-eligibility"), default="all")
    p.add_argument("--profile", choices=PROFILES, help="scientific experiment or collection; main/main_smoke select all five topics")
    p.add_argument("--part", choices=("measure", "micro", "pair"), action="append",
                   help="execution part; repeat to combine (default: all). measure/pair are mesoscopic")
    p.add_argument("--set", dest="parameter_overrides", action="append", metavar="NAME=JSON",
                   help="override a parameter; solver/grid choices apply to mesoscopic parts")
    p.add_argument("--where", action="append", metavar="NAME=JSON",
                   help="select existing design coordinates; repeated names select their union")
    p.add_argument("--task-where", action="append", metavar="NAME=JSON",
                   help="run/resume/export only: select frozen tasks without changing the plan; repeated names select their union")
    p.add_argument("--task-ids-file", type=Path, metavar="PATH",
                   help="run/resume/export only: JSON array of frozen task IDs, intersected with --task-where")
    p.add_argument("--request", dest="request_overrides", action="append", metavar="NAME=JSON",
                   help="override a scientific recording/stopping request option")
    p.add_argument("--source", action="append", metavar="[PART=]PATH",
                   help="analysis input; repeat to combine batches. Explicit pair inputs replace embedded predictions")
    p.add_argument(
        "--run-dir", type=Path, help="frozen dataset/bulk run; slot actions accept an energy archive or shard directory"
    )
    p.add_argument("--work-dir", type=Path, help="new bulk run directory")
    p.add_argument("--publish-dir", type=Path)
    p.add_argument("--output-dir", type=Path, help="local analysis bundle or figure destination")
    p.add_argument("--figure", choices=("scaling", "recommendation", "matched", "numerical_controls", "response_factors", "population_micro", "population_release"),
                   action="append", help="publication layout to render; repeat to select several")
    p.add_argument("--plot-set", action="append", metavar="NAME=JSON",
                   help="select physical/solver parameters for plotting without changing the frozen data")
    p.add_argument("--comparison-metric", choices=("relative_mean_absolute_gap", "integrated_absolute_gap"),
                   help="scaling/numerical_controls plots: normalized or raw absolute energy integral on the selected window")
    p.add_argument("--comparison-horizon", type=positive_float, metavar="T",
                   help="common_observed only: require actual energy coverage through scaled time T; omit to use the cohort's common observed endpoint")
    p.add_argument("--comparison-window-policy", dest="window_policy", choices=("common_observed", "pair_max_last_value"),
                   help="plot/run/resume only: use pairwise maximum observed endpoints with last-value hold (default), or a strictly observed common window")
    p.add_argument("--network-dir", type=Path, help="portable matched-snapshot analysis export for Figure 1(b-d)")
    p.add_argument(
        "--intuition-graph",
        choices=("restructured", "event"),
        help="legacy field-source selector: restructured uses --network-dir, event uses the main analysis; panel (a) is always a schematic",
    )
    p.add_argument("--control-dir", type=Path, help="persistent local APFS control/spool directory")
    p.add_argument("--model-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--micro-root", type=Path)
    p.add_argument("--meso-root", type=Path)
    p.add_argument("--concurrency", type=parse_concurrency, default=4)
    p.add_argument(
        "--binding-batch", action="store_true", help="let measure tasks use the mesoscopic binding batch runner"
    )
    p.add_argument("--backend", choices=("purego", "accelerate", "openblas"))
    p.add_argument("--horizon", type=float)
    p.add_argument(
        "--phase",
        choices=("run", "analyze", "plot"),
        action="append",
        help="run/resume stages; repeat to select several (default: all three)",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="recompute analysis exports and statistics; scientific raw records are unchanged",
    )
    p.add_argument("--spool-mib", type=int, default=4096, help="aggregate binary/staged-record allowance")
    p.add_argument(
        "--tables-only", action="store_true", help="retained CLI option; figures read authenticated observation stores"
    )
    p.add_argument("--dynamics", choices=("hk", "deffuant"), help="energy-slot update rule")
    p.add_argument("--epsilon", type=float, help="energy-slot confidence radius")
    p.add_argument("--alpha", type=float, help="energy-slot influence parameter")
    p.add_argument("--ratio", type=float, help="energy-slot q/alpha")
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    from .evidence.selection import parse_selection
    from .evidence.task_scope import parse_task_scope

    try:
        a.selection = (
            parse_selection(a.part, a.parameter_overrides, a.where, a.request_overrides)
            if any((a.part, a.parameter_overrides, a.where, a.request_overrides)) else None
        )
        task_ids = None
        if a.task_ids_file is not None:
            task_ids = json.loads(a.task_ids_file.read_text(encoding="utf-8"))
            if not isinstance(task_ids, list):
                raise ValueError("--task-ids-file must contain a JSON array")
        a.task_scope = parse_task_scope(a.task_where, task_ids) if a.task_where or a.task_ids_file else None
    except (OSError, ValueError) as error:
        p.error(str(error))
    try:
        a.plot_parameters = None
        if a.plot_set:
            from .evidence.publication import parse_parameters

            a.plot_parameters = parse_parameters(a.plot_set)
    except ValueError as error:
        p.error(str(error))
    if (a.figure or a.plot_set) and a.action not in ("plot", "run", "resume"):
        p.error("--figure and --plot-set belong to plot/run/resume")
    if (a.comparison_metric is not None or a.comparison_horizon is not None or a.window_policy is not None) and a.action not in ("plot", "run", "resume"):
        p.error("comparison metric, horizon and window policy belong to plot/run/resume")
    a.comparison_metric = a.comparison_metric or "relative_mean_absolute_gap"
    a.window_policy = a.window_policy or "pair_max_last_value"
    if a.comparison_horizon is not None and a.window_policy != "common_observed":
        p.error("--comparison-horizon requires --comparison-window-policy common_observed")
    if a.task_scope is not None:
        if a.action not in ("run", "resume", "export"):
            p.error("--task-where and --task-ids-file belong to run/resume/export")
        if a.action in ("run", "resume") and set(a.phase or ()) != {"run"}:
            p.error("task filters require --phase run; export the selected tasks before separate analysis")
    if a.source:
        if a.action != "analyze":
            p.error("--source is an analysis input; use a separate analyze command")
        if a.output_dir is None:
            p.error("multi-source analysis requires --output-dir")
        if a.run_dir is not None:
            p.error("use --run-dir for one dataset or --source for explicit input composition")
        from .evidence.analyze import analyze

        return analyze(output=a.output_dir, force=a.force, sources=a.source)
    if a.selection is not None and a.action not in ("plan", "run", "resume"):
        p.error("execution selection belongs to plan/run/resume; analysis reads selected frozen sources")
    if a.action == "illustrate":
        if a.output_dir is None:
            p.error("illustrate requires --output-dir")
        if a.illustration in ("all", "finite-exposure"):
            from .illustrations.finite_exposure import render

            render(a.output_dir)
        if a.illustration in ("all", "rewiring-eligibility"):
            from .illustrations.rewiring_eligibility import render

            render(a.output_dir)
        return
    saved_profile = None
    saved_plan = {}
    if a.run_dir and (a.run_dir / "plan.json").is_file():
        saved_plan = json.loads((a.run_dir / "plan.json").read_text())
        saved_profile = saved_plan.get("profile")
    if (a.profile == "network_snapshot" or saved_profile == "network_snapshot") and a.selection is None and a.task_scope is None and "selection" not in saved_plan and a.action != "export":
        from .evidence.network_snapshot import dispatch

        return dispatch(a)
    if a.action in ("run", "resume"):
        from .run import launch

        a.resume = a.action == "resume"
        a.work_dir = a.run_dir if a.resume else a.work_dir
        if a.work_dir is None or a.publish_dir is None:
            p.error("run requires --work-dir; resume requires --run-dir; both require --publish-dir")
        return launch(a)
    if a.action == "plan":
        if a.work_dir is None:
            p.error("plan requires --work-dir")
        from .study import plan

        profile = cast(MainProfile, a.profile or "main")
        return plan(a.work_dir / "evidence" / profile, profile, a.horizon, selection=a.selection)
    if a.run_dir is None:
        p.error(f"{a.action} requires --run-dir")
    if a.action in ("fit-slot", "plot-slot"):
        required = ("dynamics", "epsilon", "alpha", "ratio", "output_dir")
        missing = ["--" + name.replace("_", "-") for name in required if getattr(a, name) is None]
        if missing:
            p.error(f"{a.action} requires {' '.join(missing)}")
        from .energy_scan.slot import export_slot

        return export_slot(
            a.run_dir,
            a.output_dir,
            dynamics=a.dynamics,
            alpha=a.alpha,
            epsilon=a.epsilon,
            ratio=a.ratio,
            plot=a.action == "plot-slot",
        )
    directory = dataset_directory(a.run_dir)
    if a.action == "export":
        if a.output_dir is None:
            p.error("export requires --output-dir")
        from .evidence.bundle import export_raw

        selected = a.task_scope.select(read_plan(directory / "plan.json")["tasks"]) if a.task_scope else None
        return export_raw(directory, a.output_dir, force=a.force,
                          task_ids=[task["id"] for task in selected] if selected is not None else None)
    if a.action == "plot":
        from .evidence.figures import plot

        output = a.output_dir or (directory / "figures_csv" if a.tables_only else None)
        if a.network_dir or a.intuition_graph:
            return plot(directory, output, network_dir=a.network_dir, intuition_graph=a.intuition_graph,
                        figures=a.figure, parameters=a.plot_parameters, comparison_metric=a.comparison_metric,
                        comparison_horizon=a.comparison_horizon, window_policy=a.window_policy)
        return plot(directory, output, figures=a.figure, parameters=a.plot_parameters,
                    comparison_metric=a.comparison_metric, comparison_horizon=a.comparison_horizon,
                    window_policy=a.window_policy)
    if a.action == "analyze":
        from .evidence.analyze import analyze

        return Workflow({"analyze": lambda: analyze(directory, a.output_dir, force=a.force)}).dispatch("analyze")
    if a.action == "status":
        from common.io.records import record_path
        from theory.runtime.completed import cached

        frozen = read_plan(directory / "plan.json")
        available = []
        for task in frozen["tasks"]:
            raw = directory / task["kind"] / "raw"
            path = raw / (task["id"] + ".npz") if task["kind"] == "measure" else record_path(raw, task["id"])
            if path.exists() and cached(path, task, task["kind"]):
                available.append(task["id"])
        counts = coverage(frozen["tasks"], available)
        result = {
            "planned": counts["planned"],
            "valid_raw_records": counts["completed"],
            "raw_available": any((directory / kind / "raw").is_dir() for kind in ("measure", "micro", "pair")),
            "analysis_available": (directory / "analysis_manifest.json").is_file(),
            "export_report": json.loads((directory / "report.json").read_text())
            if (directory / "report.json").exists()
            else None,
        }
        print(json.dumps(result, indent=2))
        return result


if __name__ == "__main__":
    main()
