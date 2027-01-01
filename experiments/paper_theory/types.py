"""Central study-owned frozen-plan and run metadata types; no design defaults.

Library physics/record types live in theory.types and generic storage/build
contracts in common.types. Declaring a schema does not rewrite frozen data.
"""

from typing import Any, Literal, TypeAlias

from typing_extensions import NotRequired, TypedDict

from common.types import Backend, RuntimeBinding, ScientificSources
from theory.types import ReleaseProtocol, Task

MainTopic: TypeAlias = Literal["matched_relaxation", "recommendation", "scaling", "numerics", "matched", "population", "network_snapshot"]
MainProfile: TypeAlias = Literal[
    "main",
    "main_smoke",
    "manuscript_20261012",
    "manuscript_20261012_smoke",
    "recommendation",
    "scaling",
    "numerics",
    "matched",
    "matched_relaxation",
    "smoke_matched_relaxation",
    "population",
    "population_micro",
    "smoke_recommendation",
    "smoke_scaling",
    "smoke_numerics",
    "smoke_matched",
    "smoke_population",
    "network_snapshot",
    "composed",
    # Frozen pre-rename profiles retain their original bytes and identities.
    "main_recommendation",
    "main_smoke_recommendation",
    "main_scaling",
    "main_smoke_scaling",
    "main_numerics",
    "main_smoke_numerics",
    "main_matched",
    "main_smoke_matched",
    "main_population",
    "main_smoke_population",
]
MainRole: TypeAlias = Literal["matched_relaxation", "effects", "scaling", "numerics", "closure", "matched", "population", "network_snapshot"]


class NumericalBaseline(TypedDict):
    bins: int
    quadrature: int
    dt: float


class AnalysisProtocol(ReleaseProtocol):
    terminal_peak_protocol: NotRequired[dict[str, Any]]
    solver_protocol: NotRequired[str]
    scientific_methods: NotRequired[list[str]]
    initial_laws: NotRequired[dict[str, str]]
    shared_initial_state: NotRequired[bool]
    initial_law_scope: NotRequired[str]
    claim_scope: NotRequired[str]
    numerical_baseline: NumericalBaseline
    main_population_bins: int
    main_population_quadrature: int
    population_horizon_tau: float
    population_kernels: list[list[str | float]]
    population_ratio: float
    population_claim: str
    population_stop_policy: NotRequired[str]
    population_max_steps: NotRequired[int]
    main_snapshot_tau: float
    baseline_alpha: float
    baseline_epsilon: float
    confidence_radii: list[float]
    opinion_tolerance_policy: NotRequired[Literal["match_epsilon", "fixed"]]
    matched_population: int
    matched_bins: int
    matched_quadrature: int
    adaptive_measure_stopping: bool
    maximum_horizon_tau: float
    measure_stopping: str
    relaxation: NotRequired[dict[str, Any]]


class TaskSubset(TypedDict):
    source_plan: "FrozenMainPlan"
    task_ids: list[str]


class MainPlan(TypedDict):
    schema: Literal[1]
    profile: MainProfile
    analysis_protocol: AnalysisProtocol
    tasks: list[Task]
    selection: NotRequired[dict[str, Any]]
    task_subset: NotRequired[TaskSubset]


class FrozenMainPlan(MainPlan):
    plan_fingerprint: str


class RunManifest(TypedDict):
    schema: Literal[1]
    work_dir: str
    publish_dir: str
    profile: MainProfile
    horizon: float | None
    backend: Backend
    sources: ScientificSources
    request_schema_sha256: str
    reproduction_contract: NotRequired[dict[str, Any]]
    selection: NotRequired[dict[str, Any]]


class CoverageRow(TypedDict):
    id: str
    kind: Literal["measure", "micro", "pair"]
    roles: str
    complete: bool


class ProvenanceRow(TypedDict):
    id: str
    sha256: str
    path: str


class EvidenceReport(TypedDict):
    schema: Literal[1]
    profile: MainProfile
    plan_fingerprint: str
    planned: int
    completed: int
    missing: list[str]
    measure: int
    early_stopped_measure: int
    observed_measure_horizon_range: list[float]
    micro: int
    pair: NotRequired[int]
    matched_comparisons: NotRequired[int]
    conditional_cohorts: int
    confirmed_measure_rows: int
    analysis_protocol: AnalysisProtocol
    bindings: dict[str, RuntimeBinding]
    initial_and_process_controls: str
    claim_scope: str
    source_scope: NotRequired[str]
