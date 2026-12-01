"""Historical main-scan design; task IDs and axis order are immutable data identities."""

from itertools import product
from ehk.domain import Coordinates, Task
from ehk.micro.scenarios import ScenarioMetadata, create_scenario_metadata, reproducible_metadata

PROFILE = "main_scan"
STATISTICS_MODE = "gradation"
INFLUENCE_AXIS = (0.005, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1.0)
REWIRING_AXIS = (0.005, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1.0)
REPOST_AXIS = (0.0, 0.1, 0.25, 0.5)
GRADATION_RECOMMENDATIONS = {
    "st": ("StructureM9", 0),
    "op0": ("OpinionM9", 0),
    "op2": ("OpinionM9", 2),
    "op6": ("OpinionM9", 6),
}
AXES = {
    "replicate": tuple(range(12)),
    "rewiring": REWIRING_AXIS,
    "influence": INFLUENCE_AXIS,
    "repost": REPOST_AXIS,
    "recommendation": tuple(GRADATION_RECOMMENDATIONS),
}


def historical_tasks() -> list[ScenarioMetadata]:
    return [
        create_scenario_metadata(
            f"s_grad_sim{replicate}_rw{i_rw}_dc{i_dc}_rt{i_rt}_{recommendation}",
            rewiring=rewiring,
            influence=influence,
            repost_rate=repost,
            recsys_type=GRADATION_RECOMMENDATIONS[recommendation][0],
            post_retain_count=GRADATION_RECOMMENDATIONS[recommendation][1],
        )
        for replicate, (i_rw, rewiring), (i_dc, influence), (i_rt, repost), recommendation in product(
            AXES["replicate"],
            enumerate(REWIRING_AXIS),
            enumerate(INFLUENCE_AXIS),
            enumerate(REPOST_AXIS),
            AXES["recommendation"],
        )
    ]


def execution_tasks(*, seed_namespace: str) -> list[Task]:
    """Retain the original independent coordinate seeds for a new main-scan generation."""
    tasks = []
    for metadata, values in zip(historical_tasks(), product(*AXES.values()), strict=True):
        replicate, rewiring, influence, repost, recommendation = values
        coordinates = Coordinates(replicate=replicate, rewiring=rewiring, influence=influence,
                                  repost=repost, recommendation=recommendation)
        identity = {"namespace": seed_namespace, "study": STATISTICS_MODE, "coordinates": coordinates}
        tasks.append(Task(id=metadata.UniqueName, coordinates=coordinates,
                          metadata=reproducible_metadata(metadata, identity)))
    return tasks
