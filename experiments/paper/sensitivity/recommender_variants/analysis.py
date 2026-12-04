"""Task-specific coverage and paired concentration/noise effects."""

from dataclasses import dataclass

import pandas as pd

from common.statistics import student_t_mean_interval
from ehk.analysis import arms as shared
from ehk.domain import MeanInterval, rows_frame
from experiments.paper.sensitivity.recommender_variants import design as cfg


def _opinion(zeta, noise):
    return f"OpinionRandomZeta{zeta}Noise{noise:g}"


FACTORIAL_CONTRASTS = {
    **{
        f"OpinionRandom_zeta_{zeta}_minus_1_noise_{noise:g}": ((_opinion(zeta, noise), 1), (_opinion(1, noise), -1))
        for zeta in (4, 16)
        for noise in cfg.NOISES
    },
    **{
        f"OpinionRandom_noise_0.1_minus_0_zeta_{zeta}": ((_opinion(zeta, 0.1), 1), (_opinion(zeta, 0), -1))
        for zeta in cfg.ZETAS
    },
    **{
        f"OpinionRandom_interaction_zeta_{zeta}_minus_1": (
            (_opinion(zeta, 0.1), 1),
            (_opinion(1, 0.1), -1),
            (_opinion(zeta, 0), -1),
            (_opinion(1, 0), 1),
        )
        for zeta in (4, 16)
    },
    **{
        f"StructureRandom_zeta_{zeta}_minus_1": ((f"StructureRandomZeta{zeta}", 1), ("StructureRandomZeta1", -1))
        for zeta in (4, 16)
    },
    **{
        f"OpinionRandom_noise_2_minus_0.1_zeta_{zeta}": ((_opinion(zeta, 2), 1), (_opinion(zeta, 0.1), -1))
        for zeta in cfg.ZETAS
    },
}


@dataclass(frozen=True)
class VariantColumns:
    recommender: str
    zeta: float | None = None
    score_noise: float | None = None
    query_noise: float | None = None


@dataclass(kw_only=True)
class VariantCoverageRow:
    setting: str
    sensitivity: str
    repost: float
    arm: str
    recommender: str
    zeta: float | None
    score_noise: float | None
    query_noise: float | None
    binary_sha256: str | None
    planned: int = 0
    completed: int = 0


@dataclass(kw_only=True)
class FactorialSummary(MeanInterval):
    sensitivity: str
    epsilon: float
    history: int
    setting: str
    repost: float | str
    stage: str
    contrast: str
    metric: str


def completed_task_ids(plan, records):
    cfg.validate_plan(plan)
    return {
        task.id
        for task in plan.tasks
        if task.id in records and set(records[task.id].arms) == set(cfg.variant_arms(plan.protocol, task))
    }


def _variant_columns(metadata, configuration):
    parameters = metadata.RecSysParams.with_overrides(configuration.parameters)
    recommender = configuration.recommender
    if recommender == "OpinionRandom":
        return VariantColumns(recommender, parameters.Steepness, parameters.OpRandomNoiseStd)
    if recommender == "StructureRandom":
        return VariantColumns(recommender, parameters.Steepness)
    if recommender in ("Opinion", "OpinionM9"):
        return VariantColumns(recommender, query_noise=parameters.NoiseStd)
    if recommender in ("Structure", "StructureM9"):
        return VariantColumns(recommender, score_noise=parameters.NoiseStd)
    return VariantColumns(recommender)


def read_study(directory, study=None):
    if study is not None and study != cfg.STUDY:
        raise ValueError(f"not an implementation-comparison study: {study}")
    return shared.read_study(directory, validate_plan=cfg.validate_plan)


def study_tables(plan, records, *, binding=None):
    cfg.validate_plan(plan)
    for task in plan.tasks:
        if task.id in records and set(records[task.id].arms) - set(cfg.variant_arms(plan.protocol, task)):
            raise ValueError(f"unplanned implementation arm: {task.id}")
    configurations = cfg.variant_arms(plan.protocol)
    runs, trajectories = shared.study_tables(
        plan,
        records,
        binding=binding,
        arm_columns=lambda metadata, name: _variant_columns(metadata, configurations[name]),
        factor_columns=("recommender", "zeta", "score_noise", "query_noise"),
    )
    if not runs.empty:
        stops = pd.DataFrame(
            [
                dict(task_id=task.id, arm=name, stopped_at=arm.stopped_at, stop_reason=arm.stop_reason)
                for task in plan.tasks
                if task.id in records
                for name, arm in records[task.id].arms.items()
            ]
        )
        runs = runs.merge(stops, on=["task_id", "arm"], validate="one_to_one")
    return runs, trajectories


def coverage_by_setting(plan, records):
    return shared.coverage_by_setting(plan, records, completed=completed_task_ids(plan, records))


def completed_cell_task_ids(plan, records):
    return shared.completed_cell_task_ids(plan, records, coverage=coverage_by_setting(plan, records))


def contrast_table(runs):
    arms = tuple(runs["arm"].unique())
    pairs = [(arm, "Random") for arm in arms if arm != "Random"]
    pairs += [
        (arm, "OpinionM9" if arm.startswith("Opinion") else "StructureM9")
        for arm in arms
        if arm.startswith(("Opinion", "Structure")) and arm not in ("OpinionM9", "StructureM9")
    ]
    pairs += [("Opinion", "Structure"), ("OpinionM9", "StructureM9")]
    pairs += [(f"OpinionRandomZeta{zeta}Noise0", f"StructureRandomZeta{zeta}") for zeta in cfg.ZETAS]
    pairs += [(name + "Noise0", name) for family in cfg.VARIANTS.values() for name in family]
    return shared.contrast_table(runs, list(dict.fromkeys(pairs)), metrics=cfg.EFFECTS)


def variant_arm_coverage(plan, records, *, binding=None):
    cfg.validate_plan(plan)
    groups = {}
    for task in plan.tasks:
        repost = task.metadata.HKParams.RepostRate
        available = records[task.id].arms if task.id in records else {}
        for name, configuration in cfg.variant_arms(plan.protocol, task).items():
            key = task.setting, repost, name
            binary_sha256 = shared._arm_binary_sha256(binding, name, available.get(name))
            if key not in groups:
                factors = _variant_columns(task.metadata, configuration)
                groups[key] = VariantCoverageRow(
                    setting=task.setting,
                    sensitivity=task.sensitivity,
                    repost=repost,
                    arm=name,
                    recommender=factors.recommender,
                    zeta=factors.zeta,
                    score_noise=factors.score_noise,
                    query_noise=factors.query_noise,
                    binary_sha256=binary_sha256,
                )
            group = groups[key]
            if binary_sha256 is not None:
                if group.binary_sha256 not in (None, binary_sha256):
                    raise ValueError(f"arm uses different binaries across repeats: {name}")
                group.binary_sha256 = binary_sha256
            group.planned += 1
            group.completed += name in available
    return rows_frame(groups.values(), VariantCoverageRow)


def factor_effects(plan, runs):
    """Estimate only prespecified contrasts using their own matched planned tasks."""
    cfg.validate_plan(plan)
    if plan.schema == 6:
        from .historical_design import FACTORIAL_CONTRASTS as contrasts
    else:
        contrasts = FACTORIAL_CONTRASTS
    summaries = []
    for identifying, block in shared.analysis_strata(runs):
        for stage, phases in block.groupby("stage"):
            for name, terms in contrasts.items():
                keys = [arm for arm, _ in terms]
                selected = phases[phases["arm"].isin(keys)]
                if selected.empty:
                    continue
                for metric in cfg.EFFECTS:
                    paired = selected.pivot(index="task_id", columns="arm", values=metric)
                    if not set(keys) <= set(paired.columns):
                        continue
                    observations = paired[keys].astype(float).dropna()
                    values = sum(observations[arm] * coefficient for arm, coefficient in terms)
                    estimate = student_t_mean_interval(values)
                    summaries.append(
                        FactorialSummary(
                            sensitivity=identifying.sensitivity,
                            epsilon=identifying.epsilon,
                            history=identifying.history,
                            setting=identifying.setting,
                            repost=identifying.repost,
                            stage=stage,
                            contrast=name,
                            metric=metric,
                            n=estimate.n,
                            mean=estimate.mean,
                            lo=estimate.lo,
                            hi=estimate.hi,
                        )
                    )
    return rows_frame(summaries, FactorialSummary)
