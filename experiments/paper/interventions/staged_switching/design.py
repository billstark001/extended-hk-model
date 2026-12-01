"""Activity-selected checkpoint switching experiment."""
from dataclasses import replace
from ehk.domain import LateActivity
from ehk.metrics.pathway import EXCESS_THRESHOLD, SEPARATION_THRESHOLD
from experiments.paper.comparison_protocol import (
    SETTINGS, CROSS_SETTINGS, REPLICATES, REPOST_RATES, CORE_EPSILON, CORE_HISTORY,
    SENSITIVITIES, REFERENCE_HORIZON, RECOMMENDER_PARAMS, NODE_COUNT, POST_SLOTS, EFFECTS,
    observation_steps, generate_comparison_tasks, comparison_protocol, validate_comparison_plan,
)

STUDY = "staged"
DESIGN_VERSION = 4
REFERENCE = "OpinionM9"
SWITCH = "StructureM9"
FOLLOWUP = 512
STAGE_CHECKPOINTS = (0, 16, 32, 64, 128, 256, 512, 768, 1024, 1536, REFERENCE_HORIZON)
STAGES = ("early", "middle", "late")
LATE_ACTIVITY = LateActivity(opinion_shift=1e-3, rewires=1e-2, earliest_step=128, intervals=2)
MIN_STAGE_EFFECT = .05


def generate_tasks(study=STUDY):
    if study != STUDY:
        raise ValueError(f"not a staged switching study: {study}")
    return generate_comparison_tasks(study, seed_namespace=0, include_sensitivities=True,
                                     horizon=REFERENCE_HORIZON + FOLLOWUP)


def design_protocol(study=STUDY):
    if study != STUDY:
        raise ValueError(f"not a staged switching study: {study}")
    return replace(comparison_protocol(include_sensitivities=True, late_trace=True),
        reference=REFERENCE, switch=SWITCH, window=FOLLOWUP, checkpoints=STAGE_CHECKPOINTS,
        late_activity=LATE_ACTIVITY, min_stage_effect=MIN_STAGE_EFFECT)


def validate_plan(plan):
    validate_comparison_plan(plan, profile=STUDY, version=DESIGN_VERSION)


def select_stages(points):
    """Select the first eligible checkpoint of each stage along the reference."""
    selected = {}
    quiet = 0
    for point in points:
        step, state, activity = point.step, point.pathway, point.exposure
        updates = activity.updates
        if (
            updates
            and activity.absolute_shift / updates <= LATE_ACTIVITY.opinion_shift
            and activity.rewires / updates <= LATE_ACTIVITY.rewires
        ):
            quiet += 1
        else:
            quiet = 0
        if step not in STAGE_CHECKPOINTS:
            continue
        elevated = state.separation >= SEPARATION_THRESHOLD or (
            state.excess_concordance is not None and state.excess_concordance >= EXCESS_THRESHOLD
        )
        if quiet >= LATE_ACTIVITY.intervals and step >= LATE_ACTIVITY.earliest_step:
            selected["late"] = point
            break
        if elevated and "early" in selected:
            selected.setdefault("middle", point)
        elif not elevated and "middle" not in selected:
            selected.setdefault("early", point)
    return selected
