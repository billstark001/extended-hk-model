"""Pure microscopic population ensembles with the EHK natural-stop rule.

The original population and manuscript profiles retain their frozen comparison
protocols. This profile owns the longer, independently executable microscopic
experiment; its observation grid is not a mesoscopic prediction.
"""

from math import isfinite
from typing import cast

from theory.types import MicroTask

from ..types import MainPlan, MainProfile
from .main_design import StudyDesign, StudySettings
from .selection import MESOSCOPIC_PARAMETERS, ExperimentSelection, apply_selection

PROFILE: MainProfile = "population_micro"
MAX_STEPS = 20_000
POPULATIONS = (250, 500, 1000, 2000, 4000)
KERNEL_INDICES = (0, 2, 4)


def design(horizon: float | None = None, *, selection: ExperimentSelection | None = None) -> MainPlan:
    """Plan all populations, laws and repetitions without reading existing data.

    Horizons use tau, as in the public theory CLI. Unless explicitly shortened,
    the horizon follows alpha so that the physical cap remains 20,000 rounds.
    Selection can choose coordinates, but cannot turn this profile into a pair
    experiment or extend its physical cap.
    """
    parameters = selection.parameters if selection is not None else {}
    numerical = set(parameters) & MESOSCOPIC_PARAMETERS
    if numerical:
        raise ValueError(
            "population_micro has no mesoscopic part; numerical replacements are unavailable: "
            + ", ".join(sorted(numerical))
            + ". Its microscopic observation grid is fixed at B161."
        )
    alpha = parameters.get("alpha", 0.02)
    requested = parameters.get("horizon", horizon)
    maximum = MAX_STEPS * alpha
    selected_horizon = maximum if requested is None else requested
    if not isfinite(selected_horizon) or not 0 < selected_horizon <= maximum:
        raise ValueError("population_micro horizon must be positive and at most 20000 * alpha")
    settings = StudySettings(
        horizon=selected_horizon,
        populations=POPULATIONS,
        population_kernel_indices=KERNEL_INDICES,
        population_horizon=selected_horizon,
        snapshot_taus=(4.0, 24.0, 30.0, 120.0, 240.0, selected_horizon),
        adaptive_stopping=False,
    )
    plan = StudyDesign(settings).freeze(PROFILE, ("population",))
    for source in plan["tasks"]:
        task = cast(MicroTask, source)
        task["execution"] = "micro_only"
        task["micro_stopping"] = {"mode": "ehk_natural"}
    plan = apply_selection(plan, selection)
    protocol = plan["analysis_protocol"]
    protocol["population_stop_policy"] = "ehk_natural"
    protocol["population_max_steps"] = MAX_STEPS
    protocol["population_claim"] = "pure microscopic population structure and conditional process variation"
    return cast(MainPlan, plan)
