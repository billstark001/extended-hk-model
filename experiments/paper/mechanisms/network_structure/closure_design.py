"""Paired structure/random content-recommendation comparison of network closure."""

from itertools import product
from ehk.domain import Coordinates, Task
from ehk.micro.scenarios import ScenarioMetadata, create_scenario_metadata, reproducible_metadata

PROFILE = "closure_comparison"
NO_HISTORY_PROFILE = "closure_comparison_kh0"
STATISTICS_MODE = "replicate"
REPLICATES = 100
RECOMMENDATIONS = {"rn": "Random", "st": "StructureM9"}
AXES = {"replicate": tuple(range(REPLICATES)), "recommendation": tuple(RECOMMENDATIONS)}
INFLUENCE = .05
REWIRING = .05
REPOST_RATE = .1
TOLERANCE = .45
HISTORY = 3
RECOMMENDATION_SLOTS = 10
MAX_STEPS = 20_000
NODE_COUNT = 500
FOLLOW_COUNT = 15


def historical_tasks(*, history: int = HISTORY) -> list[ScenarioMetadata]:
    """Keep archived kh=3 names; kh=0 is a separate explicitly named design."""
    if history not in (0, HISTORY):
        raise ValueError("closure-comparison history must be 0 or 3")
    return [create_scenario_metadata(
        f"s_rep_sim{replicate}_{key}" + ("_kh0" if history == 0 else ""),
        rewiring=REWIRING, influence=INFLUENCE, repost_rate=REPOST_RATE,
        recsys_type=policy, recsys_count=RECOMMENDATION_SLOTS, post_retain_count=history,
        tolerance=TOLERANCE, max_sim_step=MAX_STEPS,
    ) for replicate, (key, policy) in product(range(REPLICATES), RECOMMENDATIONS.items())]


def execution_tasks(*, seed_namespace: str, history: int = HISTORY) -> list[Task]:
    """Pair algorithms/history by initialization seed, independently of the confidence scan."""
    tasks = []
    for metadata, (replicate, key) in zip(historical_tasks(history=history),
                                        product(range(REPLICATES), RECOMMENDATIONS), strict=True):
        coordinates = Coordinates(replicate=replicate, recommendation=key)
        identity = {"namespace": seed_namespace, "study": PROFILE, "replicate": replicate}
        tasks.append(Task(id=metadata.UniqueName, coordinates=coordinates,
                          metadata=reproducible_metadata(metadata, identity,
                                                         node_count=NODE_COUNT, follow_count=FOLLOW_COUNT)))
    return tasks
