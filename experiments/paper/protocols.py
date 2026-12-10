"""Canonical paper-study registry; scientific designs live with their owning question."""

from dataclasses import dataclass
from functools import partial
from typing import Callable

from common.experiments.registry import TaskRegistry
from ehk.domain import RANKED_TIE_RULE, OriginalProtocol, Plan, ScenarioMetadata, Task

from .main_scan import design as main_scan
from .main_scan.activity_platform import design as activity_platform
from .mechanisms.network_structure import closure_design
from .mechanisms.pathway_formation import design as pathway_formation
from .sensitivity.confidence_boundary import design as confidence_boundary

SEED_NAMESPACE = "ehk-paper-recalculation-v1"


@dataclass(frozen=True)
class StudyDesign:
    historical_tasks: Callable[[], list[ScenarioMetadata]]
    execution_tasks: Callable[..., list[Task]]
    axes: dict[str, tuple]
    statistics_mode: str | None
    paired: bool = False


TASKS = TaskRegistry({
    "main_scan": StudyDesign(main_scan.historical_tasks, main_scan.execution_tasks, main_scan.AXES, "gradation"),
    "confidence_boundary": StudyDesign(confidence_boundary.historical_tasks, confidence_boundary.execution_tasks,
                                       confidence_boundary.AXES, "epsilon", True),
    "pathway_cases": StudyDesign(pathway_formation.historical_tasks, pathway_formation.execution_tasks,
                                  pathway_formation.CASE_AXES, None),
    "closure_comparison": StudyDesign(closure_design.historical_tasks, closure_design.execution_tasks,
                                      closure_design.AXES, "replicate", True),
    "confidence_boundary_kh0_local": StudyDesign(
        partial(confidence_boundary.historical_tasks, history=0, local=True),
        partial(confidence_boundary.execution_tasks, history=0, local=True),
        confidence_boundary.LOCAL_AXES, "epsilon", True),
    "closure_comparison_kh0": StudyDesign(partial(closure_design.historical_tasks, history=0),
                                          partial(closure_design.execution_tasks, history=0),
                                          closure_design.AXES, "replicate", True),
    "activity_platform": StudyDesign(activity_platform.historical_tasks, activity_platform.execution_tasks,
                                      activity_platform.AXES, "gradation"),
})


def generate_tasks(name: str) -> list[ScenarioMetadata]:
    """Historical declarations for source authentication, without retroactive RNG claims."""
    return TASKS.select(name)[0].historical_tasks()


def execution_tasks(name: str, *, seed_namespace: str = SEED_NAMESPACE) -> list[Task]:
    if not isinstance(seed_namespace, str) or not seed_namespace.strip():
        raise ValueError("seed_namespace must be a nonempty string")
    return TASKS.select(name)[0].execution_tasks(seed_namespace=seed_namespace)


def make_plan(name: str, *, seed_namespace: str = SEED_NAMESPACE) -> Plan[OriginalProtocol]:
    design = TASKS.select(name)[0]
    return Plan(schema=3, study="paper", profile=name,
                protocol=OriginalProtocol(seed_namespace=seed_namespace,
                    rng="ehk-paired-initialization-pcg-v1" if design.paired else "ehk-independent-pcg-v1",
                    axes=design.axes, legacy_unique_names=True, ranked_tie_rule=RANKED_TIE_RULE),
                tasks=tuple(execution_tasks(name, seed_namespace=seed_namespace)))
