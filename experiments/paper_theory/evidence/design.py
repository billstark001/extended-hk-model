"""Scientific topic selection through the shared named-task registry."""

from typing import cast

from common.experiments.registry import TaskRegistry
from common.io.json import fingerprint

from ..types import MainPlan, MainProfile, MainTopic
from . import main_design, main_smoke_design, manuscript_design
from .selection import ExperimentSelection, apply_selection

MANUSCRIPT = "manuscript_20261012"
MANUSCRIPT_SMOKE = "manuscript_20261012_smoke"

REGISTRY = TaskRegistry(
    {
        **{t: (t, False) for t in main_design.TOPICS},
        **{f"smoke_{t}": (t, True) for t in main_design.TOPICS},
        "network_snapshot": ("network_snapshot", False),
        "population_micro": ("population", False),
        "matched_relaxation": ("matched_relaxation", False),
        "smoke_matched_relaxation": ("matched_relaxation", True),
    },
    {
        "main": main_design.TOPICS,
        "main_smoke": tuple(f"smoke_{t}" for t in main_design.TOPICS),
        MANUSCRIPT: main_design.TOPICS,
        MANUSCRIPT_SMOKE: tuple(f"smoke_{t}" for t in main_design.TOPICS),
    },
)
PROFILES = REGISTRY.names


def canonical_profile(profile: str) -> MainProfile:
    """Interpret saved pre-rename metadata without registering CLI/code aliases."""
    legacy = {f"main_{t}" for t in main_design.TOPICS} | {f"main_smoke_{t}" for t in main_design.TOPICS}
    return cast(MainProfile, profile.removeprefix("main_") if profile in legacy else profile)


def plan_profile(profile: str) -> MainProfile:
    """Separate a source-blueprint owner name from its immutable saved payload."""
    return cast(MainProfile, {MANUSCRIPT: "main", MANUSCRIPT_SMOKE: "main_smoke"}.get(profile, profile))


def reproduction_contract(profile: str, horizon: float | None = None) -> dict | None:
    """Authenticate the old design while identifying newly bound production runtimes."""
    if profile not in (MANUSCRIPT, MANUSCRIPT_SMOKE):
        return None
    payload = manuscript_design.design(smoke=profile == MANUSCRIPT_SMOKE, horizon=horizon)
    return dict(
        profile=profile,
        plan_profile=plan_profile(profile),
        source_commit=manuscript_design.SOURCE_COMMIT,
        source_file=manuscript_design.SOURCE_FILE,
        source_design_sha256=manuscript_design.SOURCE_DESIGN_SHA256,
        source_protocol_sha256=manuscript_design.SOURCE_PROTOCOL_SHA256,
        exact_design_fingerprint=fingerprint(payload),
        horizon_override=horizon,
        runtime_reproduction="current-production-sources",
        scope="Exact source design and seed coordinates with explicitly bound current production runtimes; "
        "not a restoration of historical executables, trajectories or their numerical equivalence",
    )


def topics(profile: str) -> tuple[MainTopic, ...]:
    return tuple(t for t, _ in REGISTRY.select(canonical_profile(profile)))


def is_smoke(profile: str) -> bool:
    return all(smoke for _, smoke in REGISTRY.select(canonical_profile(profile)))


def design(
    profile: MainProfile = "main", horizon: float | None = None, *, selection: ExperimentSelection | None = None
) -> MainPlan:
    if profile in (MANUSCRIPT, MANUSCRIPT_SMOKE):
        plan = cast(MainPlan, manuscript_design.design(smoke=profile == MANUSCRIPT_SMOKE, horizon=horizon))
        # The historical blueprint is an immutable scientific IO contract.
        # A requested selection is an explicitly identified derived design.
        return apply_selection(plan, selection) if selection is not None else plan
    if profile == "network_snapshot":
        from .network_snapshot import design as snapshot_design

        plan = snapshot_design(horizon)
        return apply_selection(plan, selection) if selection is not None else plan
    if profile in ("matched_relaxation", "smoke_matched_relaxation"):
        from .relaxation_design import design as relaxation_design

        return relaxation_design(profile, horizon, selection=selection)
    if profile == "population_micro":
        from .population_micro import design as microscopic_design

        return microscopic_design(horizon, selection=selection)
    selected = REGISTRY.select(profile)
    module = main_smoke_design if all(smoke for _, smoke in selected) else main_design
    # The two modules are independently typed; avoid losing their callable type.
    if module is main_smoke_design:
        return main_smoke_design.design(profile, tuple(t for t, _ in selected), horizon, selection=selection)
    return main_design.design(profile, tuple(t for t, _ in selected), horizon, selection=selection)
