"""Full-trajectory recommendation implementation sensitivity protocol."""
from dataclasses import replace
from ehk.domain import ArmConfiguration, RecommendationProtocol, RecommenderParams
from experiments.paper.comparison_protocol import (
    SETTINGS, CROSS_SETTINGS, REPLICATES, REPOST_RATES, CORE_EPSILON, CORE_HISTORY,
    SENSITIVITIES, REFERENCE_HORIZON, RECOMMENDER_PARAMS, NODE_COUNT, POST_SLOTS, EFFECTS,
    observation_steps, generate_comparison_tasks, comparison_protocol, validate_comparison_plan,
)

STUDY = "recommender_variants"
DESIGN_VERSION = 4
SEED_NAMESPACE = 2
REFERENCE = "OpinionM9"
VARIANTS = {
    "Opinion": ("Opinion", "OpinionM9", "OpinionRandom"),
    "Structure": ("Structure", "StructureM9", "StructureRandom"),
}


def variant_arms(protocol: RecommendationProtocol | None = None) -> dict[str, ArmConfiguration]:
    """Use the exact registry in the selected scientific protocol."""
    if protocol is not None and protocol.variant_arms is not None:
        return protocol.variant_arms
    families = VARIANTS if protocol is None else protocol.variants
    if families is None:
        raise ValueError("implementation protocol requires policy families")
    arms = {
        policy: ArmConfiguration(recommender=policy, parameters=RecommenderParams())
        for family in families.values() for policy in family
    }
    if protocol is None:
        arms.update({
            f"OpinionRandomZeta{zeta}Noise{noise}": ArmConfiguration(
                recommender="OpinionRandom",
                parameters=RecommenderParams(Steepness=float(zeta), OpRandomNoiseStd=float(noise)),
            )
            for zeta, noise in ((1, 0), (4, 0), (4, 2))
        })
    return arms



def generate_tasks(study=STUDY):
    if study != STUDY:
        raise ValueError(f"not an implementation-comparison study: {study}")
    return generate_comparison_tasks(study, seed_namespace=SEED_NAMESPACE, include_sensitivities=True,
                                     horizon=REFERENCE_HORIZON)


def design_protocol(study=STUDY):
    if study != STUDY:
        raise ValueError(f"not an implementation-comparison study: {study}")
    return replace(comparison_protocol(include_sensitivities=True),
                   variants=dict(VARIANTS), variant_arms=variant_arms())


def validate_plan(plan):
    validate_comparison_plan(plan, profile=STUDY, version=DESIGN_VERSION)
