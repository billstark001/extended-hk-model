"""Create bounded native histories and exercise the authenticated alignment route."""
from __future__ import annotations

from common.runtime.concurrency import parse_concurrency, validate_concurrency

import argparse
from dataclasses import replace
from pathlib import Path

from common.experiments.plans import freeze_manifest
from common.io.json import atomic_json
from ehk.analysis.bundle import export_bundle, read_bundle_manifest
from ehk.domain import Binding, FullResult, Plan, PolicyChange, StageResult, StagedResult, read_plan
from ehk.micro import paired
from experiments.paper.comparison_protocol import comparison_protocol, generate_comparison_tasks, observation_steps

POINTS = ((.03, .10), (.05, .05), (.10, .03))


def input_plan(profile):
    if profile not in ('staged', 'recommender_variants'):
        raise ValueError('alignment smoke supports staged and recommender_variants inputs')
    tasks = tuple(replace(task, metadata=replace(task.metadata, MaxSimulationStep=64))
                  for task in generate_comparison_tasks(profile, seed_namespace=90 if profile == 'staged' else 91,
                        include_sensitivities=False, horizon=64)
                  if task.replicate == 0 and task.metadata.HKParams.RepostRate == .1
                  and (task.metadata.HKParams.Influence, task.metadata.HKParams.RewiringRate) in POINTS)
    protocol = replace(comparison_protocol(include_sensitivities=False), reference='OpinionM9',
                       switch='StructureM9', reference_horizon=64, window=32)
    schema = 4
    if profile == 'recommender_variants':
        from experiments.paper.sensitivity.recommender_variants.design import (
            DESIGN_VERSION, LOCAL_REPOST, LOCAL_SETTING, VARIANTS, main_arms,
        )
        protocol = replace(protocol, variants=dict(VARIANTS), variant_arms=main_arms(),
                           variant_local_arms={}, variant_local_setting=LOCAL_SETTING,
                           variant_local_repost=LOCAL_REPOST, fixed_horizon=True)
        schema = DESIGN_VERSION
    return Plan(schema=schema, study='paper_recommendation', profile=profile, protocol=protocol, tasks=tasks)


def _run_task(profile, binary, dataset, task):
    if profile == 'recommender_variants':
        from experiments.paper.sensitivity.recommender_variants.design import main_arms
        registry = main_arms()
        arms = {name: None if spec.recommender == 'OpinionM9' else PolicyChange(recommender=spec.recommender, at=0)
                for name, spec in registry.items()}
        return FullResult(arms=paired.paired(binary, dataset, task, 'full', 0, 64, arms,
            parameters={name: spec.parameters for name, spec in registry.items()}, observation_steps=observation_steps))
    reference = paired.observe(binary, dataset, task, 'reference', 'reference', observation_steps(64), checkpoints=(16,))
    checkpoint = next(point for point in reference.endpoints if point.step == 16)
    arms = paired.paired(binary, dataset, task, 'early', 16, 32,
        {'hold': None, 'switch': PolicyChange(recommender='StructureM9', at=16)},
        source=paired.checkpoint_path(dataset, task, 'reference', 'reference', 16), observation_steps=observation_steps)
    return StagedResult(reference=reference, stages={'early': StageResult(checkpoint=checkpoint, arms=arms)})


def create_inputs(directory, binary, *, concurrency=3):
    validate_concurrency(concurrency)
    from experiments.paper.study_registry import study_services

    directory, binary = Path(directory).resolve(), Path(binary).resolve()
    bundles = []
    for profile in ('staged', 'recommender_variants'):
        dataset = directory / 'native-inputs' / profile
        freeze_manifest(dataset / 'scope.json', dict(scope='bounded native input for validation only',
            groups=3, population=500, reference_horizon=64, checkpoint=16 if profile == 'staged' else 0))
        result = paired.run_dataset(dataset, binary, concurrency,
            plan_factory=lambda profile=profile: input_plan(profile),
            binding_factory=lambda plan, path, digest: Binding(binary_sha256=digest),
            task_runner=lambda task, plan, binding, previous, progress, profile=profile, dataset=dataset:
                _run_task(profile, binary, dataset, task),
            result_arms=lambda result: ([result.reference, *(arm for block in result.stages.values() for arm in block.arms.values())]
                if isinstance(result, StagedResult) else result.arms.values()), resume=True)
        if result.state != 'complete':
            raise RuntimeError(f'validation native inputs incomplete: {profile}/{result.state}')
        reader, analyzer = study_services(dataset)
        output = directory / 'bundles' / profile
        if (output / 'data/manifest.json').is_file():
            manifest = read_bundle_manifest(output)
            frozen = read_plan(dataset / 'plan.json')
            if manifest.plan_fingerprint != frozen.plan_fingerprint or manifest.completed != len(frozen.tasks):
                raise ValueError('existing validation bundle differs from its complete native input')
        else:
            export_bundle(dataset, output, read_study=reader, analyze_study=analyzer, require_complete=True)
        bundles.append(output)
    return bundles


def run(directory, binary, *, concurrency=3):
    validate_concurrency(concurrency)
    from experiments.paper.validation.pathway_metrics.alignment.core import prepare
    from experiments.paper.validation.pathway_metrics.alignment.run import run as pipeline

    directory = Path(directory).resolve()
    bundles = create_inputs(directory, binary, concurrency=concurrency)
    prepared = prepare(bundles, directory / 'preparation')
    if prepared.pending_raw_paths:
        raise RuntimeError('fresh validation inputs unexpectedly lack raw records')
    result = pipeline(directory / 'preparation', directory / 'baseline', concurrency=concurrency)
    atomic_json(directory / 'verification.json', dict(scope='bounded workflow verification',
        state=result.state, prepared_paths=prepared.paths, prepared_points=prepared.points,
        completed_paths=result.collection.completed_paths, pending_paths=result.collection.pending_paths,
        failed_paths=result.collection.failed_paths))
    if result.state != 'complete':
        raise RuntimeError(f'alignment smoke incomplete: {result.state}')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--smp-binary', type=Path, required=True)
    parser.add_argument('--concurrency', type=parse_concurrency, default=3)
    args = parser.parse_args(argv)
    return run(args.directory, args.smp_binary, concurrency=args.concurrency)


if __name__ == '__main__':
    main()
