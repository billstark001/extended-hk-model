"""Concentration effects use only their own matched tasks and current protocol."""
import pandas as pd
import pytest
from dataclasses import replace
from ehk.domain import Binding, FullResult
from tests.experiments.recommendation_fixtures import arm, point
from experiments.paper.sensitivity.recommender_variants import analysis, design, study


def _plan():
    plan = study.make_plan()
    return replace(plan, tasks=(plan.tasks[0], plan.tasks[31]))


def _rows(plan, *, omit=None):
    rows = []
    for index, task in enumerate(plan.tasks):
        for name, cfg in design.variant_arms(plan.protocol, task).items():
            if (task.id, name) == omit:
                continue
            zeta = cfg.parameters.Steepness or 1
            noise = cfg.parameters.OpRandomNoiseStd or 0
            value = (index + 1) * zeta + noise * zeta
            rows.append(dict(task_id=task.id, setting=task.setting, sensitivity="core", epsilon=.45,
                history=0, repost=task.metadata.HKParams.RepostRate, stage="full", arm=name,
                **dict.fromkeys(design.EFFECTS, value)))
    return pd.DataFrame(rows)


def test_three_level_effects_and_noise_interaction_are_paired():
    plan = _plan()
    values = analysis.factor_effects(plan, _rows(plan))
    pooled = values[(values.setting == "all") & (values.metric == design.EFFECTS[0])].set_index("contrast")
    assert pooled.loc["OpinionRandom_zeta_16_minus_1_noise_0", "mean"] == 22.5
    assert pooled.loc["StructureRandom_zeta_16_minus_1", "mean"] == 22.5
    assert pooled.loc["OpinionRandom_interaction_zeta_16_minus_1", "mean"] == pytest.approx(1.5)
    assert pooled.loc["OpinionRandom_noise_0.1_minus_0_zeta_16", "mean"] == pytest.approx(1.6)
    assert pooled.n.eq(2).all()


def test_missing_arm_changes_only_affected_pair_counts():
    plan = _plan()
    values = analysis.factor_effects(plan, _rows(plan, omit=(plan.tasks[1].id, "OpinionRandomZeta1Noise0")))
    pooled = values[(values.setting == "all") & (values.metric == design.EFFECTS[0])].set_index("contrast")
    assert pooled.loc["OpinionRandom_interaction_zeta_16_minus_1", "n"] == 1
    assert pooled.loc["OpinionRandom_zeta_16_minus_1_noise_0.1", "n"] == 2
    assert pooled.loc["StructureRandom_zeta_16_minus_1", "n"] == 2


def test_current_records_bind_the_actual_executable_and_reject_wrong_hash():
    plan = _plan()
    plan.tasks = plan.tasks[:1]
    configurations = design.variant_arms(plan.protocol, plan.tasks[0])
    binding = Binding(binary_sha256="current", arm_binary_sha256=dict.fromkeys(configurations, "current"))
    observed = {name: arm(endpoints=(point(separation=.1),), binary_sha256="current") for name in configurations}
    records = {plan.tasks[0].id: FullResult(arms=observed)}
    runs, _ = analysis.study_tables(plan, records, binding=binding)
    assert len(runs) == 14 and set(runs.binary_sha256) == {"current"}
    observed["Random"].binary_sha256 = "wrong"
    with pytest.raises(ValueError, match="binary does not match"):
        analysis.study_tables(plan, records, binding=binding)
