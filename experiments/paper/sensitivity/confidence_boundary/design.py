"""Paired confidence-radius selection and a bounded no-history check."""

from itertools import product
from ehk.domain import Coordinates, Task
from ehk.micro.scenarios import ScenarioMetadata, create_scenario_metadata, reproducible_metadata

PROFILE = "confidence_boundary"
LOCAL_PROFILE = "confidence_boundary_kh0_local"
STATISTICS_MODE = "epsilon"
REPLICATES = 100
TOLERANCE_AXIS = (.05, .10, .15, .20, .25, .30, .35, .40, .45, .50, .55, .60, .70, .80, .90, 1.)
LOCAL_TOLERANCE_AXIS = (.35, .45, .55)
INFLUENCE = .05
REWIRING = .05
REPOST_RATE = .1
RECOMMENDER = "Random"
RECOMMENDATION_SLOTS = 10
HISTORY = 3
MAX_STEPS = 20_000
NODE_COUNT = 500
FOLLOW_COUNT = 15
AXES = {"replicate": tuple(range(REPLICATES)), "tolerance": TOLERANCE_AXIS}
LOCAL_AXES = {"replicate": tuple(range(REPLICATES)), "tolerance": LOCAL_TOLERANCE_AXIS}


def historical_tasks(*, history: int = HISTORY, local: bool = False) -> list[ScenarioMetadata]:
    """Return unseeded design declarations; never assign seeds to archived records."""
    if history not in (0, HISTORY):
        raise ValueError("confidence-boundary history must be 0 or 3")
    tolerances = LOCAL_TOLERANCE_AXIS if local else TOLERANCE_AXIS
    return [create_scenario_metadata(
        f"s_eps_sim{replicate}_to{TOLERANCE_AXIS.index(tolerance)}" + ("_kh0" if history == 0 else ""),
        rewiring=REWIRING, influence=INFLUENCE, repost_rate=REPOST_RATE,
        recsys_type=RECOMMENDER, recsys_count=RECOMMENDATION_SLOTS, post_retain_count=history,
        tolerance=tolerance, max_sim_step=MAX_STEPS,
    ) for replicate, tolerance in product(range(REPLICATES), tolerances)]


def execution_tasks(*, seed_namespace: str, history: int = HISTORY, local: bool = False) -> list[Task]:
    """Each replicate shares initial graph/opinions and root RNG across epsilon and history.

    A common seed does not promise identical subsequent process draws after treatments diverge.
    The no-history check uses the same 100 initialization seeds, with its intended post supply.
    """
    tasks = []
    tolerances = LOCAL_TOLERANCE_AXIS if local else TOLERANCE_AXIS
    for metadata, (replicate, tolerance) in zip(historical_tasks(history=history, local=local),
                                               product(range(REPLICATES), tolerances), strict=True):
        coordinates = Coordinates(replicate=replicate, tolerance=tolerance)
        identity = {"namespace": seed_namespace, "study": PROFILE, "replicate": replicate}
        tasks.append(Task(id=metadata.UniqueName, coordinates=coordinates,
                          metadata=reproducible_metadata(metadata, identity,
                                                         node_count=NODE_COUNT, follow_count=FOLLOW_COUNT)))
    return tasks
