"""Shared scientific comparison grid for intervention and recommender sensitivity studies."""

from itertools import product
from dataclasses import replace
from ehk.domain import Task, Rng, RecommenderParams, Sensitivity, RecommendationProtocol, RecordingProtocol, TrajectoryPrecision, RANKED_TIE_RULE
from ehk.micro.scenarios import create_scenario_metadata
from ehk.metrics.pathway import EXCESS_THRESHOLD, OBSERVATION_INTERVAL, SEPARATION_THRESHOLD

REPLICATES = 16

SETTING_PARAMS = [0.01, 0.03, 0.05, 0.10, 0.30]
CROSS_SETTINGS = [(0.01, 0.10), (0.03, 0.30), (0.10, 0.01), (0.30, 0.03)]
# Appending preserves the parameter coordinates used by existing RNG seeds.
SETTINGS = [*zip(SETTING_PARAMS, reversed(SETTING_PARAMS)), *CROSS_SETTINGS]
REPOST_RATES = (0.0, 0.1, 0.25)
CORE_EPSILON = 0.45
CORE_HISTORY = 0
SENSITIVITY_SETTING = (0.05, 0.05)
SENSITIVITY_REPOST = 0.1
SENSITIVITIES = (
    ("epsilon", 0.35, CORE_HISTORY),
    ("epsilon", 0.55, CORE_HISTORY),
    ("history", CORE_EPSILON, 2),
    ("history", CORE_EPSILON, 6),
)

REFERENCE_HORIZON = 2048

RECOMMENDER_PARAMS = RecommenderParams(MixRate=0.1, NoiseStd=0.1, OpRandomNoiseStd=2.0,
    RandomRatio=0.0, Tolerance=0.4, Steepness=1.0, UseCache=True, LogRecommendations=False)

NODE_COUNT = 500
POST_SLOTS = 10


def observation_steps(horizon: int) -> list[int]:
    return [*range(0, horizon, OBSERVATION_INTERVAL), horizon]


EFFECTS = ("separation_change", "excess_change", "cross_camp_per_update", "fill", "rewires_per_update", "opinion_shift_per_update")


def generate_comparison_tasks(study, *, seed_namespace, include_sensitivities, horizon):
    """Preserve coordinates and seeds independently of each study's module location."""
    coordinates = [(setting, repost, "core", CORE_EPSILON, CORE_HISTORY)
                   for setting, repost in product(SETTINGS, REPOST_RATES)]
    if include_sensitivities:
        coordinates.extend((SENSITIVITY_SETTING, SENSITIVITY_REPOST, axis, epsilon, history)
                           for axis, epsilon, history in SENSITIVITIES)
    tasks = []
    for replicate, ((influence, rewiring), repost, sensitivity, epsilon, history) in product(range(REPLICATES), coordinates):
        setting = f"al{round(100 * influence):02}_q{round(100 * rewiring):02}_e{round(100 * epsilon):02}_kh{history}"
        name = f"s_{study}_{setting}_p{round(100 * repost):02}_sim{replicate:02}"
        coordinate = SETTINGS.index((influence, rewiring)) * len(REPOST_RATES) + REPOST_RATES.index(repost)
        seed = (seed_namespace << 40) + coordinate * REPLICATES + replicate
        metadata = create_scenario_metadata(name, influence=influence, rewiring=rewiring, repost_rate=repost,
            recsys_type="OpinionM9", post_retain_count=history, tolerance=epsilon,
            recsys_count=POST_SLOTS, max_sim_step=horizon)
        metadata = replace(metadata, NodeCount=NODE_COUNT, NodeFollowCount=15,
            RecSysParams=replace(RECOMMENDER_PARAMS), RNG=Rng(Algorithm="pcg64-dxsm-v1",
                Seed1=f"0x{0x45484B0000000000 + seed:016x}", Seed2=f"0x{0xB9B7B4FFFFFFFFFF - seed:016x}"))
        tasks.append(Task(id=name, setting=setting, sensitivity=sensitivity, replicate=replicate, metadata=metadata))
    return tasks


def comparison_protocol(*, include_sensitivities, late_trace=False):
    return RecommendationProtocol(replicates=REPLICATES, settings=tuple(SETTINGS), repost_rates=REPOST_RATES,
        core_epsilon=CORE_EPSILON, core_history=CORE_HISTORY,
        sensitivities=tuple(Sensitivity(axis=axis, epsilon=epsilon, history=history, setting=SENSITIVITY_SETTING,
            repost=SENSITIVITY_REPOST) for axis, epsilon, history in SENSITIVITIES) if include_sensitivities else (),
        cadence=OBSERVATION_INTERVAL,
        recording=RecordingProtocol(backend="persistent_smp", AgentNumber=True, OpinionSum=True,
            RewiringEvent=True, PostEvent=True, ViewPostsEvent=False, ViewPostsDetails=False,
            TrajectoryPrecision=TrajectoryPrecision(opinions="float64", opinion_sums="float64"),
            prefix="replay_from_initialization_with_checkpoint_physical_and_rng_equality",
            late_trace="followup_feed_details_jsonl_gzip" if late_trace else None),
        exposure="interval_counters_and_late_feed_trace" if late_trace else "interval_counters",
        separation_threshold=SEPARATION_THRESHOLD, excess_threshold=EXCESS_THRESHOLD,
        cross_camp_margin_in_epsilon=.25, reference_horizon=REFERENCE_HORIZON,
        terminal_major_mass=.02, ranked_tie_rule=RANKED_TIE_RULE)


def validate_comparison_plan(plan, *, profile, version):
    # Version 3 is retained solely to read already-produced manuscript datasets.
    if plan.study != "paper_recommendation" or plan.profile != profile or plan.schema not in (3, version):
        raise ValueError(f"unexpected {profile} experiment plan or design version")
