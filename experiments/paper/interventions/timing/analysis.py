"""Within-initial-state timing effects and completion coverage."""
from ehk.analysis import arms as shared
from experiments.paper.interventions.timing import design as cfg

CONTRASTS = (("state", "fixed"), ("state", "hold"), ("state", "always_structure"))


def read_study(directory, study=None):
    if study is not None and study != cfg.STUDY:
        raise ValueError(f"not a timing study: {study}")
    return shared.read_study(directory, validate_plan=cfg.validate_plan)


def completed_task_ids(plan, records):
    cfg.validate_plan(plan)
    return {task.id for task in plan.tasks if task.id in records}


def study_tables(plan, records, *, binding=None):
    cfg.validate_plan(plan)
    return shared.study_tables(plan, records, binding=binding)


def coverage_by_setting(plan, records):
    return shared.coverage_by_setting(plan, records, completed=completed_task_ids(plan, records))


def completed_cell_task_ids(plan, records):
    return shared.completed_cell_task_ids(plan, records, coverage=coverage_by_setting(plan, records))


def contrast_table(runs):
    return shared.contrast_table(runs, CONTRASTS, metrics=cfg.EFFECTS)
