"""Select work from an authenticated frozen plan without changing scientific identities."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any, TypeVar

from theory.parameters import Parameters

from .selection import PARAMETERS, TASK_FILTERS, parse_assignments

T = TypeVar("T", bound=Mapping[str, Any])
COORDINATES = PARAMETERS | TASK_FILTERS | {"kind", "id", "eligibility"}


@dataclass(frozen=True)
class TaskScope:
    """Operational filters: union within a coordinate, intersection across coordinates."""

    where: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)
    ids: tuple[str, ...] | None = None

    def __post_init__(self):
        if self.ids is not None and (
            not self.ids or any(not isinstance(item, str) or not item for item in self.ids)
            or len(self.ids) != len(set(self.ids))
        ):
            raise ValueError("task IDs must be a nonempty array of unique nonempty strings")
        unknown = set(self.where) - COORDINATES
        if unknown:
            raise ValueError(f"unknown task coordinates: {', '.join(sorted(unknown))}")
        if any(not values for values in self.where.values()):
            raise ValueError("task coordinate filters require at least one allowed value")
        if any(
            not isinstance(value, (str, int, float)) or isinstance(value, bool)
            or isinstance(value, float) and not isfinite(value)
            for values in self.where.values() for value in values
        ):
            raise ValueError("task coordinate filters must contain finite JSON scalars")

    def select(self, tasks: Iterable[T]) -> list[T]:
        """Return original task specifications in plan order, including unfinished tasks."""
        candidates = list(tasks)
        identifiers = set(self.ids) if self.ids is not None else None
        unknown = (set(self.where.get("id", ())) | (identifiers or set())) - {task["id"] for task in candidates}
        if unknown:
            raise ValueError(f"unknown frozen task IDs: {', '.join(sorted(map(str, unknown)))}")
        selected = []
        defaults = asdict(Parameters())
        for task in candidates:
            if identifiers is not None and task["id"] not in identifiers:
                continue
            coordinates = {**defaults, **task.get("parameters", {}), **{
                name: task[name] for name in TASK_FILTERS | {"kind", "id"} if name in task
            }}
            if "relaxation" in task:
                coordinates["eligibility"] = task["relaxation"]["eligibility"]
            if all(coordinates.get(name) in values for name, values in self.where.items()):
                selected.append(task)
        if not selected:
            raise ValueError("task scope selects no frozen tasks")
        return selected

    def to_dict(self) -> dict[str, Any]:
        return {
            "where": {name: list(values) for name, values in self.where.items()},
            **({"task_ids": list(self.ids)} if self.ids is not None else {}),
        }

    def receipt(self, plan: Mapping[str, Any]) -> dict[str, Any]:
        """Describe the intended scope, never infer completeness from existing records."""
        tasks = self.select(plan["tasks"])
        return {
            "source_plan_fingerprint": plan["plan_fingerprint"],
            "source_planned": len(plan["tasks"]),
            "selected_planned": len(tasks),
            "task_scope": self.to_dict(),
            "task_ids": [task["id"] for task in tasks],
        }


def parse_task_scope(values: Sequence[str] | None, ids: Sequence[str] | None = None) -> TaskScope:
    return TaskScope(
        {name: tuple(allowed) for name, allowed in parse_assignments(values, repeated=True).items()},
        tuple(ids) if ids is not None else None,
    )
