"""Long-trajectory implementation, concentration and noise comparisons."""

from dataclasses import replace
from itertools import product

from ehk.domain import ArmConfiguration, RecommendationProtocol, RecommenderParams
from experiments.paper.comparison_protocol import (
    EFFECTS,
    comparison_protocol,
    generate_comparison_tasks,
    observation_steps,
)

__all__ = [
    "EFFECTS",
    "observation_steps",
    "generate_tasks",
    "design_protocol",
    "validate_plan",
    "main_arms",
    "local_arms",
    "variant_arms",
    "is_local",
]

STUDY = "recommender_variants"
DESIGN_VERSION = 5
SEED_NAMESPACE = 2
REFERENCE = "OpinionM9"
REFERENCE_HORIZON = 20_000
ZETAS = (1, 4, 16)
NOISES = (0.0, 0.1)
VARIANTS = {"Opinion": ("Opinion", "OpinionM9"), "Structure": ("Structure", "StructureM9")}
LOCAL_SETTING = (0.05, 0.05)
LOCAL_REPOST = 0.1


def _configuration(recommender, **parameters):
    return ArmConfiguration(recommender=recommender, parameters=RecommenderParams(**parameters))


def main_arms():
    arms = {"Random": _configuration("Random")}
    arms.update({name: _configuration(name, NoiseStd=0.1) for names in VARIANTS.values() for name in names})
    arms.update(
        {
            f"OpinionRandomZeta{zeta}Noise{noise:g}": _configuration(
                "OpinionRandom", Steepness=float(zeta), OpRandomNoiseStd=noise, RandomRatio=0.0
            )
            for zeta, noise in product(ZETAS, NOISES)
        }
    )
    arms.update(
        {
            f"StructureRandomZeta{zeta}": _configuration(
                "StructureRandom", Steepness=float(zeta), RandomRatio=0.0, NoiseStd=0.0
            )
            for zeta in ZETAS
        }
    )
    return arms


def local_arms():
    arms = {f"{name}Noise0": _configuration(name, NoiseStd=0.0) for names in VARIANTS.values() for name in names}
    arms.update(
        {
            f"OpinionRandomZeta{zeta}Noise2": _configuration(
                "OpinionRandom", Steepness=float(zeta), OpRandomNoiseStd=2.0, RandomRatio=0.0
            )
            for zeta in ZETAS
        }
    )
    return arms


def is_local(task, protocol):
    hk = task.metadata.HKParams
    return (
        task.sensitivity == "core"
        and (hk.Influence, hk.RewiringRate) == protocol.variant_local_setting
        and hk.RepostRate == protocol.variant_local_repost
        and task.metadata.PostRetainCount == protocol.core_history
        and hk.Tolerance == protocol.core_epsilon
    )


def variant_arms(protocol: RecommendationProtocol | None = None, task=None):
    """Return the recorded arm union, or the exact arms planned for one task."""
    if protocol is None:
        protocol = design_protocol()
    if protocol.variant_arms is None or protocol.variant_local_arms is None:
        raise ValueError("implementation protocol requires explicit main and local arm registries")
    arms = dict(protocol.variant_arms)
    if task is None or is_local(task, protocol):
        arms.update(protocol.variant_local_arms)
    return arms


def generate_tasks(study=STUDY):
    if study != STUDY:
        raise ValueError(f"not an implementation-comparison study: {study}")
    return generate_comparison_tasks(
        study, seed_namespace=SEED_NAMESPACE, include_sensitivities=True, horizon=REFERENCE_HORIZON
    )


def design_protocol(study=STUDY):
    if study != STUDY:
        raise ValueError(f"not an implementation-comparison study: {study}")
    return replace(
        comparison_protocol(include_sensitivities=True),
        reference_horizon=REFERENCE_HORIZON,
        fixed_horizon=False,
        variants=dict(VARIANTS),
        variant_arms=main_arms(),
        variant_local_arms=local_arms(),
        variant_local_setting=LOCAL_SETTING,
        variant_local_repost=LOCAL_REPOST,
    )


def validate_plan(plan):
    if plan.schema == 6:
        from .historical_design import validate_plan as validate_historical

        return validate_historical(plan)
    if plan.study != "paper_recommendation" or plan.profile != STUDY or plan.schema != DESIGN_VERSION:
        raise ValueError("unexpected recommender_variants experiment plan profile or design version")
    protocol = plan.protocol
    if (
        protocol.variant_arms != main_arms()
        or protocol.variant_local_arms not in ({}, local_arms())
        or type(protocol.fixed_horizon) is not bool
        or protocol.variant_local_setting != LOCAL_SETTING
        or protocol.variant_local_repost != LOCAL_REPOST
    ):
        raise ValueError("implementation comparison protocol differs from its declared arms or stopping rule")
