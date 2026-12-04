"""Explicit regeneration of the completed-20261120 nine-arm scientific design.

The model Git source, not old observations or a manuscript checkout, supplies
this design. Schema 6 denotes newly generated observations under the selected
executable. It does not turn them into the original schema-3, mixed-build data.
"""

from __future__ import annotations

import subprocess
from dataclasses import replace
from itertools import product
from pathlib import Path

from common.experiments.plans import freeze_manifest
from common.io.json import fingerprint, sha
from ehk.domain import (
    ArmConfiguration,
    RecommendationProtocol,
    RecommenderParams,
    RecordingProtocol,
    Rng,
    Sensitivity,
    Task,
    TrajectoryPrecision,
)
from ehk.micro.scenarios import create_scenario_metadata

DESIGN = "completed-20261120"
DESIGN_VERSION = 6
STUDY = "recommender_variants"
REFERENCE = "OpinionM9"
REFERENCE_HORIZON = 2048
REPLICATES = 16
SETTINGS = (
    (0.01, 0.30),
    (0.03, 0.10),
    (0.05, 0.05),
    (0.10, 0.03),
    (0.30, 0.01),
    (0.01, 0.10),
    (0.03, 0.30),
    (0.10, 0.01),
    (0.30, 0.03),
)
POSTS = (0.0, 0.1, 0.25)
SENSITIVITIES = (("epsilon", 0.35, 0), ("epsilon", 0.55, 0), ("history", 0.45, 2), ("history", 0.45, 6))
VARIANTS = {
    "Opinion": ("Opinion", "OpinionM9", "OpinionRandom"),
    "Structure": ("Structure", "StructureM9", "StructureRandom"),
}
PARAMETERS = RecommenderParams(
    MixRate=0.1,
    NoiseStd=0.1,
    OpRandomNoiseStd=2.0,
    RandomRatio=0.0,
    Tolerance=0.4,
    Steepness=1.0,
    UseCache=True,
    LogRecommendations=False,
)
SOURCE = dict(
    repository="extended-hk-model",
    commit="d88950fe67d7c971bb10ecea37a20510bfb47ec3",
    path="experiments/paper/recommender_variants/design.py",
    git_blob="14994941a261a5f6833d500f9c19f0d216f58bd4",
    sha256="bfd9c1b94c2b412196953e18d576d5bdaec2c90017005b4e0cd033f6902a48a6",
    scope="Recovered scientific coordinates, seed formula, nine arms, parameters and fixed 2048-update horizon",
)
FACTORIAL_CONTRASTS = {
    "zeta_at_score_noise_0": (("OpinionRandomZeta4Noise0", 1), ("OpinionRandomZeta1Noise0", -1)),
    "zeta_at_score_noise_2": (("OpinionRandomZeta4Noise2", 1), ("OpinionRandom", -1)),
    "score_noise_at_zeta_1": (("OpinionRandom", 1), ("OpinionRandomZeta1Noise0", -1)),
    "score_noise_at_zeta_4": (("OpinionRandomZeta4Noise2", 1), ("OpinionRandomZeta4Noise0", -1)),
    "interaction": (
        ("OpinionRandomZeta4Noise2", 1),
        ("OpinionRandom", -1),
        ("OpinionRandomZeta4Noise0", -1),
        ("OpinionRandomZeta1Noise0", 1),
    ),
}


def arms():
    result = {
        name: ArmConfiguration(recommender=name, parameters=RecommenderParams())
        for family in VARIANTS.values()
        for name in family
    }
    result.update(
        {
            f"OpinionRandomZeta{zeta}Noise{noise}": ArmConfiguration(
                recommender="OpinionRandom",
                parameters=RecommenderParams(Steepness=float(zeta), OpRandomNoiseStd=float(noise)),
            )
            for zeta, noise in ((1, 0), (4, 0), (4, 2))
        }
    )
    return result


def generate_tasks():
    """Keep the original task names, seed coordinates and arm-invariant initialization."""
    coordinates = [(setting, p, "core", 0.45, 0) for setting, p in product(SETTINGS, POSTS)]
    coordinates.extend(((0.05, 0.05), 0.1, axis, epsilon, history) for axis, epsilon, history in SENSITIVITIES)
    tasks = []
    for replicate, ((alpha, q), p, sensitivity, epsilon, history) in product(range(REPLICATES), coordinates):
        setting = f"al{round(100 * alpha):02}_q{round(100 * q):02}_e{round(100 * epsilon):02}_kh{history}"
        name = f"s_{STUDY}_{setting}_p{round(100 * p):02}_sim{replicate:02}"
        seed = (2 << 40) + (SETTINGS.index((alpha, q)) * len(POSTS) + POSTS.index(p)) * REPLICATES + replicate
        metadata = create_scenario_metadata(
            name,
            influence=alpha,
            rewiring=q,
            repost_rate=p,
            recsys_type=REFERENCE,
            post_retain_count=history,
            tolerance=epsilon,
            recsys_count=10,
            max_sim_step=REFERENCE_HORIZON,
        )
        metadata = replace(
            metadata,
            NodeCount=500,
            NodeFollowCount=15,
            RecSysParams=replace(PARAMETERS),
            RNG=Rng(
                Algorithm="pcg64-dxsm-v1",
                Seed1=f"0x{0x45484B0000000000 + seed:016x}",
                Seed2=f"0x{0xB9B7B4FFFFFFFFFF - seed:016x}",
            ),
        )
        tasks.append(Task(id=name, setting=setting, sensitivity=sensitivity, replicate=replicate, metadata=metadata))
    return tasks


def protocol():
    return RecommendationProtocol(
        replicates=REPLICATES,
        settings=SETTINGS,
        repost_rates=POSTS,
        core_epsilon=0.45,
        core_history=0,
        sensitivities=tuple(
            Sensitivity(axis=axis, epsilon=epsilon, history=history, setting=(0.05, 0.05), repost=0.1)
            for axis, epsilon, history in SENSITIVITIES
        ),
        cadence=16,
        recording=RecordingProtocol(
            backend="persistent_smp",
            AgentNumber=True,
            OpinionSum=True,
            RewiringEvent=True,
            PostEvent=True,
            ViewPostsEvent=False,
            ViewPostsDetails=False,
            TrajectoryPrecision=TrajectoryPrecision(opinions="float64", opinion_sums="float64"),
            prefix="replay_from_initialization_with_checkpoint_physical_and_rng_equality",
            late_trace=None,
        ),
        exposure="interval_counters",
        separation_threshold=0.4,
        excess_threshold=0.1,
        cross_camp_margin_in_epsilon=0.25,
        reference_horizon=REFERENCE_HORIZON,
        terminal_major_mass=0.02,
        variants=dict(VARIANTS),
        variant_arms=arms(),
        fixed_horizon=True,
        variant_local_arms={},
        variant_local_setting=None,
        variant_local_repost=None,
        ranked_tie_rule=None,
    )


def validate_plan(plan):
    if plan.study != "paper_recommendation" or plan.profile != STUDY or plan.schema != DESIGN_VERSION:
        raise ValueError("unexpected completed-20261120 historical-design regeneration profile")
    if fingerprint(plan.protocol) != fingerprint(protocol()) or fingerprint(plan.tasks) != fingerprint(
        tuple(generate_tasks())
    ):
        raise ValueError("completed-20261120 design changed; keep the fixed 496-task/nine-arm protocol")


def bind_producer(plan, directory, binary):
    """Record actual executable provenance without asserting historical equivalence."""
    validate_plan(plan)
    binary = Path(binary).resolve()
    completed = subprocess.run(["go", "version", "-m", str(binary)], text=True, capture_output=True, check=False)
    if completed.returncode or not completed.stdout.strip():
        raise ValueError("Cannot authenticate the selected Go executable's build information")
    build_info = completed.stdout.replace(str(binary), "<bound-executable>", 1).strip()
    identity = dict(
        schema=1,
        design=DESIGN,
        plan_schema=DESIGN_VERSION,
        design_source=dict(SOURCE),
        implementation_sha256=sha(Path(__file__)),
        binary_sha256=sha(binary),
        binary_build_info=build_info,
        historical_observations_reused=False,
        historical_runtime_equivalence_claimed=False,
        interpretation="New observations under the explicitly bound executable; recovered historical scientific design. "
        "The original completed cohort used multiple binaries; no old observation or runtime hash is adopted.",
    )
    freeze_manifest(Path(directory) / "historical_design_provenance.json", identity)
    return build_info
