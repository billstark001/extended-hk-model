"""Select independently runnable experiment parts without naming a run batch."""

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, replace
from math import isfinite
from typing import Any, Literal, cast

from common.io.json import fingerprint
from theory.parameters import Parameters
from theory.types import MeasureOptions, Task

from ..types import MainPlan

Part = Literal["measure", "micro", "pair"]
PARTS: tuple[Part, ...] = ("measure", "micro", "pair")
PARAMETERS = frozenset(item.name for item in fields(Parameters))
MESOSCOPIC_PARAMETERS = frozenset(
    {"bins", "quadrature", "opinion_method"} | {name for name in PARAMETERS if name.startswith("moving_")}
)
TASK_FILTERS = frozenset({"initial", "branch", "initial_seed", "process_seed", "selection"})
# Output schemas are owned by the experiment. A command-line replacement
# must never drop the energies or arrays consumed by its archive/analysis.
REQUEST_OPTIONS = frozenset(MeasureOptions.__annotations__) - {
    "observable_fields", "snapshot_fields", "final_snapshot_fields", "distance_kde_subdivisions",
}


@dataclass(frozen=True)
class ExperimentSelection:
    """Parts, parameter replacements and allowed scientific coordinates.

    Numerical solver replacements apply to measure/pair parts. Microscopic
    observations retain their original projection grid, so changing the solver
    does not create a new microscopic trajectory. Physical replacements, such
    as alpha and the horizon, apply to all selected parts. Filters apply to the
    replaced coordinates; dt must remain one for microscopic/population pairs.
    Current confidence-matched designs keep the recommendation radius coupled
    to epsilon unless opinion_tolerance is explicitly replaced. Frozen source
    blueprints retain their original parameter policy.
    """

    parts: tuple[Part, ...] = PARTS
    parameters: Mapping[str, Any] = field(default_factory=dict)
    where: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)
    request_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.parts or len(set(self.parts)) != len(self.parts) or set(self.parts) - set(PARTS):
            raise ValueError("parts must be a nonempty selection of measure, micro and pair")
        unknown = set(self.parameters) - PARAMETERS
        if unknown:
            raise ValueError(f"unknown parameter replacements: {', '.join(sorted(unknown))}")
        for name, value in self.parameters.items():
            if not isinstance(value, (str, int, float)) or isinstance(value, bool) or isinstance(value, float) and not isfinite(value):
                raise ValueError(f"parameter replacement {name} must be a finite JSON scalar")
            default = getattr(Parameters(), name)
            if isinstance(default, str) != isinstance(value, str):
                raise ValueError(f"parameter replacement {name} has the wrong scalar type")
            if isinstance(default, int) and not isinstance(value, int):
                raise ValueError(f"parameter replacement {name} must be an integer")
        unknown = set(self.where) - PARAMETERS - TASK_FILTERS
        if unknown:
            raise ValueError(f"unknown coordinate filters: {', '.join(sorted(unknown))}")
        if any(not values for values in self.where.values()):
            raise ValueError("coordinate filters must contain at least one allowed value")
        if any(
            not isinstance(value, (str, int, float)) or isinstance(value, bool)
            or isinstance(value, float) and not isfinite(value)
            for values in self.where.values() for value in values
        ):
            raise ValueError("coordinate filters must contain finite JSON scalars")
        unknown = set(self.request_options) - REQUEST_OPTIONS
        if unknown:
            raise ValueError(f"unknown request options: {', '.join(sorted(unknown))}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "parts": list(self.parts),
            "parameters": dict(self.parameters),
            "where": {name: list(values) for name, values in self.where.items()},
            "request_options": deepcopy(dict(self.request_options)),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExperimentSelection":
        unknown = set(payload) - {"parts", "parameters", "where", "request_options"}
        if unknown:
            raise ValueError(f"unknown selection fields: {', '.join(sorted(unknown))}")
        return cls(
            parts=tuple(payload.get("parts", PARTS)),
            parameters=dict(payload.get("parameters", {})),
            where={name: tuple(values) for name, values in payload.get("where", {}).items()},
            request_options=deepcopy(payload.get("request_options", {})),
        )


def parse_assignments(values: Sequence[str] | None, *, repeated: bool = False) -> dict:
    result: dict[str, Any] = {}
    for assignment in values or ():
        name, separator, encoded = assignment.partition("=")
        if not separator or not name:
            raise ValueError(f"expected NAME=JSON, received {assignment!r}")
        try:
            value = json.loads(encoded)
        except ValueError as error:
            raise ValueError(f"invalid JSON for {name}: {encoded!r}") from error
        if repeated:
            result.setdefault(name, []).append(value)
        elif name in result:
            raise ValueError(f"duplicate replacement for {name}")
        else:
            result[name] = value
    return result


def parse_selection(parts=None, parameters=None, where=None, request_options=None) -> ExperimentSelection:
    """Parse repeatable CLI NAME=JSON replacements and coordinate filters."""
    return ExperimentSelection(
        parts=tuple(parts) if parts else PARTS,
        parameters=parse_assignments(parameters),
        where={name: tuple(values) for name, values in parse_assignments(where, repeated=True).items()},
        request_options=parse_assignments(request_options),
    )


def _selected_task(
    source: Mapping[str, Any], part: Part, selection: ExperimentSelection, *, match_opinion_tolerance: bool = False
) -> dict | None:
    parameters = Parameters(**source["parameters"])
    replacements = {
        name: value
        for name, value in selection.parameters.items()
        if part != "micro" or name not in MESOSCOPIC_PARAMETERS
    }
    parameters = replace(parameters, **replacements)
    if match_opinion_tolerance and "opinion_tolerance" not in replacements:
        parameters = replace(parameters, opinion_tolerance=parameters.epsilon)
    if part == "micro":
        parameters = replace(parameters, opinion_method="measure")
    coordinates = {**asdict(parameters), **{name: source[name] for name in TASK_FILTERS if name in source}}
    if any(coordinates.get(name) not in allowed for name, allowed in selection.where.items()):
        return None
    if part != "measure" and parameters.dt != 1:
        raise ValueError("micro and pair parts require dt=1, the microscopic opportunity time step")
    if part != "measure" and any(name.startswith("initial_") for name in selection.request_options):
        raise ValueError("population parts derive their initial state from the shared microscopic generator")
    parameters.validate()
    options = deepcopy(source.get("request_options", {}))
    if "stopping" in options and "relaxation" not in source:
        from .main_design import stopping_options

        options["stopping"] = stopping_options(parameters)
    for name, value in selection.request_options.items():
        if part == "micro" and name != "snapshot_taus":
            continue
        if value is None:
            options.pop(name, None)
        else:
            options[name] = deepcopy(value)
    if "snapshot_taus" in options:
        snapshots = options["snapshot_taus"]
        if any(not isinstance(t, (int, float)) or not isfinite(t) or t < 0 for t in snapshots):
            raise ValueError("snapshot_taus must contain finite nonnegative times")
        options["snapshot_taus"] = sorted({min(t, parameters.horizon) for t in snapshots})
    if part in ("micro", "pair"):
        if any(name.startswith("initial_") for name in options):
            raise ValueError("population parts derive their initial state from the shared microscopic generator")
        if "relaxation" not in source:
            options.pop("stopping", None)
    task = {name: deepcopy(value) for name, value in source.items() if name not in ("id", "roles", "execution")}
    task.update(kind=part, parameters=parameters.to_dict(), request_options=options)
    if part == "micro":
        task["execution"] = "micro_only"
    elif part == "pair":
        task["execution"] = "pair_only"
        # These process coordinates do not enter deterministic pair evolution.
        # A canonical value makes every initial state a single scheduled task.
        task["branch"] = 0
        task["process_seed"] = 0
    identifier = part + "_" + fingerprint(task)[:20]
    return {**task, "id": identifier, "roles": list(source.get("roles", []))}


def _update_protocol(plan: Mapping[str, Any], selection: ExperimentSelection) -> None:
    protocol = plan["analysis_protocol"]
    replacements = selection.parameters
    if "opinion_tolerance_policy" in protocol and "opinion_tolerance" in replacements:
        protocol["opinion_tolerance_policy"] = "fixed"
    for parameter in ("bins", "quadrature", "dt"):
        if parameter in replacements:
            protocol["numerical_baseline"][parameter] = replacements[parameter]
    for parameter in ("bins", "quadrature"):
        if parameter in replacements:
            for prefix in ("main_population_", "matched_"):
                protocol[prefix + parameter] = replacements[parameter]
    for parameter in ("alpha", "epsilon"):
        if parameter in replacements:
            protocol["baseline_" + parameter] = replacements[parameter]
    if "population" in replacements:
        protocol["matched_population"] = replacements["population"]
    tasks = plan["tasks"]
    protocol["confidence_radii"] = sorted({task["parameters"]["epsilon"] for task in tasks})
    maximum = max(task["parameters"]["horizon"] for task in tasks)
    protocol["maximum_horizon_tau"] = maximum
    protocol["prefix_taus"] = sorted({min(t, maximum) for t in protocol["prefix_taus"]})
    protocol["main_snapshot_tau"] = min(protocol["main_snapshot_tau"], maximum)
    requested_snapshots = [set(task["request_options"].get("snapshot_taus", ())) for task in tasks]
    common_snapshots = set.intersection(*requested_snapshots)
    if common_snapshots:
        target = protocol["main_snapshot_tau"]
        protocol["main_snapshot_tau"] = min(common_snapshots, key=lambda at: (abs(at - target), at))
    if "horizon" in replacements:
        protocol["population_horizon_tau"] = replacements["horizon"]
    methods = sorted({task["parameters"].get("opinion_method", "measure") for task in tasks if task["kind"] != "micro"})
    protocol["scientific_methods"] = methods
    measure = [task for task in tasks if task["kind"] == "measure"]
    protocol["adaptive_measure_stopping"] = any(
        task["request_options"].get("stopping", {}).get("mode", "fixed_steps") != "fixed_steps" for task in measure
    )
    if selection.request_options.get("stopping", ...) is None:
        protocol["measure_stopping"] = "fixed finite horizon; no adaptive stopping"


def apply_selection(plan: MainPlan, selection: ExperimentSelection | None = None) -> MainPlan:
    """Copy a design, split population parts, replace parameters and deduplicate."""
    selection = selection or ExperimentSelection()
    output = deepcopy(plan)
    match_opinion_tolerance = plan["analysis_protocol"].get("opinion_tolerance_policy") == "match_epsilon"
    tasks: dict[str, dict] = {}
    for source in plan["tasks"]:
        available = (source["kind"],) if source["kind"] != "micro" or source.get("execution") == "micro_only" \
            else ("micro", "pair")
        for part in available:
            if part not in selection.parts:
                continue
            task = _selected_task(source, cast(Part, part), selection, match_opinion_tolerance=match_opinion_tolerance)
            if task is None:
                continue
            previous = tasks.setdefault(task["id"], task)
            previous["roles"] = list(dict.fromkeys([*previous["roles"], *task["roles"]]))
    if not tasks:
        raise ValueError("the selected parts and coordinates contain no experiment tasks")
    output["tasks"] = cast(list[Task], list(tasks.values()))
    output["selection"] = selection.to_dict()
    _update_protocol(output, selection)
    return cast(MainPlan, output)
