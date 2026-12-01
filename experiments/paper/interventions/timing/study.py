"""Run independent fixed versus state-triggered interventions after staged evidence passes."""
from pathlib import Path
from dataclasses import replace
from ehk.domain import Plan, PolicyChange, FullResult, Binding, StageEvidence, RANKED_TIE_RULE
from ehk.micro import paired as runtime
from ehk.metrics.pathway import EXCESS_THRESHOLD
from experiments.paper.interventions.timing import design as cfg


def make_plan(study=cfg.STUDY):
    if study != cfg.STUDY:
        raise ValueError(f"not a timing study: {study}")
    return Plan(schema=cfg.DESIGN_VERSION, study="paper_recommendation", profile=study,
                protocol=cfg.design_protocol(), tasks=tuple(cfg.generate_tasks()))


def run_task(study, binary, directory, task, *, existing=None, on_progress=None):
    if study != cfg.STUDY:
        raise ValueError(f"not a timing study: {study}")
    switch = PolicyChange(recommender=cfg.SWITCH, at=0)

    def publish(result):
        if on_progress is not None:
            on_progress(result)

    return FullResult(arms=runtime.paired(
        binary, directory, task, "full", 0, cfg.REFERENCE_HORIZON,
        {
            "hold": None, "always_structure": switch,
            "fixed": replace(switch, at=cfg.FIXED_TRIGGER, duration=cfg.FOLLOWUP),
            "state": PolicyChange(recommender=cfg.SWITCH,excess_at_least=EXCESS_THRESHOLD,
                latest=cfg.LATEST_TRIGGER,duration=cfg.FOLLOWUP),
        }, observation_steps=cfg.observation_steps, existing=existing.arms if existing is not None else None,
        on_progress=lambda arms: publish(FullResult(arms=arms)),
    ))


def run_study(study, directory, binary, workers, *, stage_evidence=None):
    if study != cfg.STUDY:
        raise ValueError(f"not a timing study: {study}")
    directory, binary = Path(directory).resolve(), Path(binary).resolve()
    if not 1 <= workers <= 6:
        raise ValueError("timing studies support 1 through 6 concurrent processes")
    from experiments.paper.interventions.staged_switching.analysis import read_study, stage_gate

    source = Path(stage_evidence).resolve() if stage_evidence else Path(directory).resolve().parent / "staged"
    source_plan, records = read_study(source, "staged")
    if source_plan.protocol.ranked_tie_rule != RANKED_TIE_RULE:
        raise ValueError(
            "stage evidence has a different or unrecorded ranked tie rule; "
            "rerun staged with the corrected simulator in a new dataset before timing"
        )
    gate = stage_gate(source_plan.tasks, records)
    if not gate.passed:
        raise ValueError(f"stage contrast gate did not pass: {gate}")
    evidence = StageEvidence(plan=source_plan.plan_fingerprint,contrast=gate)
    return runtime.run_dataset(directory, binary, workers, plan_factory=make_plan,
        binding_factory=lambda plan, path, binary_sha: Binding(binary_sha256=binary_sha, stage_evidence=evidence),
        task_runner=lambda task, plan, binding, previous, progress: run_task(
            study, binary, directory, task, existing=previous, on_progress=progress),
        result_arms=lambda result: result.arms.values(), resume=True)
