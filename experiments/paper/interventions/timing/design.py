"""Fixed and state-triggered recommendation timing protocol."""
from dataclasses import replace
from ehk.domain import PrimaryOutcome
from ehk.metrics.pathway import EXCESS_THRESHOLD
from experiments.paper.comparison_protocol import (
    SETTINGS, REPLICATES, REPOST_RATES, CORE_EPSILON, CORE_HISTORY, REFERENCE_HORIZON,
    EFFECTS, observation_steps, generate_comparison_tasks, comparison_protocol, validate_comparison_plan,
)

STUDY = "staged_timing"
DESIGN_VERSION = 4
REFERENCE = "OpinionM9"
SWITCH = "StructureM9"
FOLLOWUP = 512
FIXED_TRIGGER = 128
LATEST_TRIGGER = 1536


def generate_tasks(study=STUDY):
    if study != STUDY:
        raise ValueError(f"not a timing study: {study}")
    return generate_comparison_tasks(study, seed_namespace=1, include_sensitivities=False,
                                     horizon=REFERENCE_HORIZON)


def design_protocol(study=STUDY):
    if study != STUDY:
        raise ValueError(f"not a timing study: {study}")
    return replace(comparison_protocol(include_sensitivities=False), reference=REFERENCE, switch=SWITCH,
        window=FOLLOWUP, fixed_trigger=FIXED_TRIGGER, latest_trigger=LATEST_TRIGGER,
        primary_outcome=PrimaryOutcome(metric="end_separation", direction="lower", comparison="state minus fixed"),
        gate_evidence="completed_core_staged_tasks")


def validate_plan(plan):
    validate_comparison_plan(plan, profile=STUDY, version=DESIGN_VERSION)
