"""Independent scheduler for full-trajectory recommendation implementations."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from common.io.json import sha
from common.io.references import resolve_path
from common.runtime.concurrency import parse_concurrency, validate_concurrency
from ehk.domain import Binding, FullResult, Plan, PolicyChange, parse_binding, to_wire
from ehk.micro import paired as runtime
from experiments.paper.sensitivity.recommender_variants import design as cfg

DESIGNS = ("current", "completed-20261120")


def make_plan(*, design="current"):
    if design == "completed-20261120":
        from . import historical_design

        return Plan(
            schema=historical_design.DESIGN_VERSION,
            study="paper_recommendation",
            profile=cfg.STUDY,
            protocol=historical_design.protocol(),
            tasks=tuple(historical_design.generate_tasks()),
        )
    if design != "current":
        raise ValueError(f"unknown implementation-comparison design: {design}")
    return Plan(
        schema=cfg.DESIGN_VERSION,
        study="paper_recommendation",
        profile=cfg.STUDY,
        protocol=cfg.design_protocol(),
        tasks=tuple(cfg.generate_tasks()),
    )


def run_task(binary, directory, task, *, protocol=None, existing=None, on_progress=None, arm_binary_sha256=None):
    protocol = protocol or cfg.design_protocol()
    configurations = cfg.variant_arms(protocol, task)
    arms = {
        name: None if spec.recommender == cfg.REFERENCE else PolicyChange(recommender=spec.recommender, at=0)
        for name, spec in configurations.items()
    }
    return FullResult(
        arms=runtime.paired(
            binary,
            directory,
            task,
            "full",
            0,
            protocol.reference_horizon,
            arms,
            parameters={name: spec.parameters for name, spec in configurations.items()},
            existing=existing.arms if existing is not None else None,
            on_progress=(lambda result: on_progress(FullResult(arms=result))) if on_progress else None,
            binary_sha256=sha(binary),
            arm_binary_sha256=arm_binary_sha256,
            observation_steps=cfg.observation_steps,
            fixed_horizon=protocol.fixed_horizon,
        )
    )


def _binding(plan, path, binary_sha):
    saved = parse_binding(json.loads(path.read_text())) if path.is_file() else None
    names = set(cfg.variant_arms(plan.protocol))
    if saved is not None:
        hashes = saved.arm_binary_sha256
        if (
            hashes is None
            or set(hashes) != names
            or any(not isinstance(value, str) or not value for value in hashes.values())
        ):
            raise ValueError(
                "variant executable bindings do not match the frozen arm registry; "
                "preserve the original binding and use a new dataset directory"
            )
    else:
        hashes = dict.fromkeys(names, binary_sha)
    return Binding(binary_sha256=binary_sha, stage_evidence=None, arm_binary_sha256=hashes)


def _cache_valid(task, result, plan, binding):
    expected = binding.arm_binary_sha256
    return (
        expected is not None
        and set(result.arms) == set(cfg.variant_arms(plan.protocol, task))
        and all(arm.binary_sha256 in (None, expected[name]) for name, arm in result.arms.items())
    )


def run_study(directory, binary, concurrency, *, design="current"):
    validate_concurrency(concurrency)
    directory, binary = (resolve_path(value, base=Path.cwd()) for value in (directory, binary))

    def binding(plan, path, binary_sha):
        result = _binding(plan, path, binary_sha)
        if plan.schema == 6:
            from .historical_design import bind_producer

            result = replace(result, binary_build_info=bind_producer(plan, path.parent, binary))
        return result

    return runtime.run_dataset(
        directory,
        binary,
        concurrency,
        plan_factory=lambda: make_plan(design=design),
        binding_factory=binding,
        task_runner=lambda task, plan, binding, previous, progress: run_task(
            binary,
            directory,
            task,
            protocol=plan.protocol,
            existing=previous,
            on_progress=progress,
            arm_binary_sha256=binding.arm_binary_sha256,
        ),
        result_arms=lambda result: result.arms.values(),
        resume=True,
        task_cache_valid=_cache_valid,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", help="Existing or new variants dataset directory.")
    parser.add_argument("--smp-binary", type=Path)
    parser.add_argument("--concurrency", type=parse_concurrency, default=4)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--design",
        choices=DESIGNS,
        default="current",
        help="Current 7056-path design, or new generation of the recovered 496x9 fixed-horizon design.",
    )
    args = parser.parse_args(argv)
    if args.plan_only:
        plan = make_plan() if args.design == "current" else make_plan(design=args.design)
        print(json.dumps(to_wire(plan), indent=2))
        return
    if args.directory is None or args.smp_binary is None:
        parser.error("directory and --smp-binary are required unless --plan-only is selected")
    if args.design == "current":
        return run_study(args.directory, args.smp_binary, args.concurrency)
    return run_study(args.directory, args.smp_binary, args.concurrency, design=args.design)


if __name__ == "__main__":
    result = main()
    if result is not None and getattr(result, "state", None) in ("partial", "failed", "interrupted"):
        raise SystemExit(1)
