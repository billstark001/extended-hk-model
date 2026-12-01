"""Scientific scope, inactive parameters and paired concentration contrasts."""
from dataclasses import replace

import pandas as pd
import pytest

from ehk.domain import FullResult
from experiments.paper.sensitivity.recommender_variants import analysis, design, study
from tests.experiments.recommendation_fixtures import arm


def test_design_has_7056_trajectories_and_local_controls_only_at_declared_cell():
    plan = study.make_plan()
    design.validate_plan(plan)
    assert len(plan.tasks) == 496
    assert len(design.main_arms()) == 14 and len(design.local_arms()) == 7
    assert sum(len(design.variant_arms(plan.protocol, t)) for t in plan.tasks) == 7056
    assert sum(design.is_local(t, plan.protocol) for t in plan.tasks) == 16
    assert all(t.metadata.MaxSimulationStep == 20000 for t in plan.tasks)
    assert plan.protocol.fixed_horizon is False
    for schema in (3, 4):
        with pytest.raises(ValueError, match="design version"):
            design.validate_plan(replace(plan, schema=schema))


def test_noise_metadata_does_not_claim_structure_random_has_effective_noise():
    task = design.generate_tasks()[0]
    specs = design.main_arms()
    structure = analysis._variant_columns(task.metadata, specs["StructureRandomZeta16"])
    assert structure.zeta == 16 and structure.score_noise is None and structure.query_noise is None
    opinion = analysis._variant_columns(task.metadata, specs["OpinionRandomZeta16Noise0.1"])
    assert opinion.score_noise == .1 and opinion.query_noise is None
    ranked = analysis._variant_columns(task.metadata, specs["Opinion"])
    assert ranked.score_noise is None and ranked.query_noise == .1


def test_local_coverage_and_completion_use_task_specific_registry():
    plan = study.make_plan()
    local = next(t for t in plan.tasks if design.is_local(t, plan.protocol))
    ordinary = plan.tasks[0]
    plan = replace(plan, tasks=(local, ordinary))
    records = {t.id: FullResult(arms={name: arm() for name in design.variant_arms(plan.protocol, t)})
               for t in plan.tasks}
    assert analysis.completed_task_ids(plan, records) == {local.id, ordinary.id}
    coverage = analysis.variant_arm_coverage(plan, records)
    assert coverage.planned.sum() == 35 and coverage.completed.sum() == 35
    assert set(coverage.loc[coverage.arm == "OpinionNoise0", "setting"]) == {local.setting}
    del records[local.id].arms["OpinionNoise0"]
    assert analysis.completed_task_ids(plan, records) == {ordinary.id}


def test_factor_effects_match_seeds_and_keep_structure_axis_distinct():
    plan = study.make_plan()
    task = next(t for t in plan.tasks if design.is_local(t, plan.protocol))
    plan = replace(plan, tasks=(task,))
    rows = []
    for name in design.variant_arms(plan.protocol, task):
        values = dict(task_id=task.id, sensitivity="core", epsilon=.45, history=0,
            setting=task.setting, repost=.1, stage="full", arm=name)
        # A common synthetic effect lets the prescribed arm arithmetic be checked.
        zeta = design.variant_arms(plan.protocol, task)[name].parameters.Steepness or 0
        noise = design.variant_arms(plan.protocol, task)[name].parameters.OpRandomNoiseStd or 0
        values.update({metric: zeta + noise for metric in design.EFFECTS})
        rows.append(values)
    result = analysis.factor_effects(plan, pd.DataFrame(rows))
    selected = result[(result.setting == "all") & (result.metric == design.EFFECTS[0])].set_index("contrast")
    assert selected.loc["StructureRandom_zeta_16_minus_1", "mean"] == 15
    assert selected.loc["OpinionRandom_noise_0.1_minus_0_zeta_16", "mean"] == pytest.approx(.1)
    assert selected.loc["OpinionRandom_interaction_zeta_16_minus_1", "mean"] == pytest.approx(0)
    assert selected.loc["OpinionRandom_noise_2_minus_0.1_zeta_16", "mean"] == pytest.approx(1.9)
