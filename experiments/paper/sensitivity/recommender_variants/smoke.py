"""Run and automatically remove a small native preparation check."""
import argparse
import tempfile
import subprocess
from dataclasses import replace
from pathlib import Path

from ehk.domain import Binding, freeze_plan
from ehk.micro.persistent import observe_persistent
from ehk.analysis.storage import StudyStore
from common.io.json import atomic_json, sha
from ehk.analysis.bundle import export_bundle
from experiments.paper.sensitivity.recommender_variants import design, study, analysis, plot
from experiments.paper.validation.pathway_metrics.alignment.core import prepare
from experiments.paper.validation.pathway_metrics.alignment.run import run as align_metrics


def run(binary):
    binary = Path(binary).resolve()
    full = study.make_plan()
    local = next(t for t in full.tasks if design.is_local(t, full.protocol))
    ordinary = full.tasks[0]
    selected = tuple(replace(t, metadata=replace(t.metadata, NodeCount=12, NodeFollowCount=3,
                                                MaxSimulationStep=2)) for t in (ordinary, local))
    with tempfile.TemporaryDirectory(prefix="ehk-recommender-variants-smoke-") as temporary:
        root = Path(temporary)
        directory = root / "dataset"
        plan = freeze_plan(directory / "plan.json", replace(full, tasks=selected,
                           protocol=replace(full.protocol, reference_horizon=2)))
        binding = Binding(binary_sha256=sha(binary), arm_binary_sha256=dict.fromkeys(design.variant_arms(plan.protocol), sha(binary)))
        atomic_json(directory / "runtime/binding.json", binding)
        counts = []
        with StudyStore(directory) as store:
            for task in plan.tasks:
                result = study.run_task(binary, directory, task, protocol=plan.protocol,
                                        arm_binary_sha256=binding.arm_binary_sha256)
                store.put_task(task, result, plan=plan, binding=binding)
                counts.append(len(result.arms))
        report = plot.analyze(directory, directory / "report", make_figures=False)
        _, records = analysis.read_study(directory)
        assert len(analysis.completed_task_ids(plan, records)) == 2
        bundle = root / "bundle"
        export_bundle(directory, bundle, read_study=analysis.read_study,
                      analyze_study=plot.analyze, require_complete=True)
        prepared = prepare([bundle], root / "metric-preparation")
        assert prepared.paths == sum(counts) and prepared.pending_raw_paths == 0
        aligned = align_metrics(root / "metric-preparation", root / "metrics",
                                concurrency=1, make_figures=False)
        assert aligned.state == "complete" and aligned.collection.completed_paths == sum(counts)
        metadata = replace(selected[0].metadata, UniqueName="natural-stop", MaxSimulationStep=80,
            HKParams=replace(selected[0].metadata.HKParams, Influence=0., RewiringRate=0., RepostRate=0.))
        try:
            natural = observe_persistent(binary, directory / "natural", metadata, [0, 16, 32, 48, 64, 80], fixed_horizon=False)
        except subprocess.CalledProcessError as error:
            raise RuntimeError((directory / "natural/natural-stop/smp.log").read_text()) from error
        assert natural.stop_reason == "halt" and natural.stopped_at == 61
        assert natural.endpoints[-1].step == 61
        assert natural.endpoints[-1].exposure.updates == 13 * metadata.NodeCount
        return dict(main_arms=counts[0], local_arms=counts[1], completed=report.completed,
                    canonical_metric_paths=prepared.paths, natural_stop=natural.stopped_at,
                    actual_terminal_window=13, cleaned=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smp-binary", type=Path, required=True)
    args = parser.parse_args(argv)
    print(run(args.smp_binary))


if __name__ == "__main__":
    main()
